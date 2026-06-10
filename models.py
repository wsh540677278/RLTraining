"""
Actor, Critic, Reference, and Reward model wrappers for RL post-training.
"""
import torch
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
import functools


def _find_decoder_layer_cls(model: nn.Module) -> type:
    """Locate the repeated transformer block class (e.g. LlamaDecoderLayer,
    Qwen2DecoderLayer) so FSDP wraps the right unit regardless of arch."""
    for module in model.modules():
        if type(module).__name__.endswith("DecoderLayer"):
            return type(module)
    raise ValueError("Could not locate a *DecoderLayer class to wrap with FSDP")


class ActorModel(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.backbone = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, use_cache=False
        )

    def forward(self, input_ids, attention_mask=None):
        return self.backbone(input_ids=input_ids, attention_mask=attention_mask)

    def log_probs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return per-token log-probs for the response portion."""
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, :-1]                         # (B, S-1, V)
        labels = input_ids[:, 1:]                               # (B, S-1)
        log_p  = torch.log_softmax(logits.float(), dim=-1)
        return log_p.gather(-1, labels.unsqueeze(-1)).squeeze(-1)  # (B, S-1)

    def generate(self, input_ids, attention_mask=None, **kwargs):
        return self.backbone.generate(
            input_ids=input_ids, attention_mask=attention_mask,
            use_cache=True, **kwargs
        )


class CriticModel(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.backbone = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, use_cache=False
        )
        hidden_size = self.backbone.config.hidden_size
        # Match the backbone dtype so FSDP can flatten params into one bucket.
        self.value_head = nn.Linear(hidden_size, 1, bias=False, dtype=torch.bfloat16)
        nn.init.zeros_(self.value_head.weight)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return per-token value estimates."""
        outputs = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True
        )
        hidden = outputs.hidden_states[-1]          # (B, S, H)
        values = self.value_head(hidden).squeeze(-1) # (B, S)
        return values


def _fsdp_wrap(model: nn.Module) -> FSDP:
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.bfloat16,
    )
    auto_wrap = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={_find_decoder_layer_cls(model)},
    )
    return FSDP(
        model,
        auto_wrap_policy=auto_wrap,
        mixed_precision=mp_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=torch.cuda.current_device(),
        use_orig_params=True,
    )


def init_models(model_name: str, device: torch.device):
    """
    Initialise all four models.
    Actor + Critic are wrapped with FSDP for training.
    Reference + Reward are frozen and kept on single GPU.
    """
    # Trainable models — FSDP sharded
    actor  = _fsdp_wrap(ActorModel(model_name))
    critic = _fsdp_wrap(CriticModel(model_name))

    # Frozen reference model — same arch as actor, no grad
    ref_model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16
    ).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Frozen reward model — classification head
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=1, torch_dtype=torch.bfloat16
    ).to(device)
    reward_model.eval()
    for p in reward_model.parameters():
        p.requires_grad_(False)

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # The sequence-classification head needs pad_token_id to find the last
    # real token when pooling over a padded batch; many base models leave it
    # unset, which crashes on batch size > 1.
    if reward_model.config.pad_token_id is None:
        reward_model.config.pad_token_id = tokenizer.pad_token_id

    return actor, critic, ref_model, reward_model, tokenizer
