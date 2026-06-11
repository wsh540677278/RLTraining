"""
Actor, Critic, Reference, and Reward model wrappers for RL post-training.
"""
import torch
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
# Question - what is AutoModelForCausalLM and how to use it?
# Answer - a HuggingFace factory that loads a pretrained CAUSAL (decoder-only,
#   left-to-right) language model by name/path and returns the correct concrete
#   class (e.g. Qwen2ForCausalLM). "CausalLM" = predicts token t+1 from tokens
#   <= t. Usage:
#     m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
#     out = m(input_ids)          # out.logits: (B, S, vocab) next-token scores
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
import functools

# A(s,a) = R(s,a) + V(s_t+1) - V(s_t), we need a reward model (R) and a value model (V) to estimate Advantage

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
        # Question - what does backbone mean here?
        # Answer - just an attribute name for the wrapped HF transformer. We
        #   COMPOSE (ActorModel "has a" transformer as self.backbone) instead of
        #   subclassing, so we can hang extra heads (e.g. the critic's value_head)
        #   and custom methods around the same base network. Nothing special about
        #   the word "backbone".
        self.backbone = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, use_cache=False
        )

    def forward(self, input_ids, attention_mask=None):
        return self.backbone(input_ids=input_ids, attention_mask=attention_mask)

    def log_probs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return per-token log-probs for the response portion."""
        # Question - can you show some examples on what do log_probs look like? And how does this calculation run?
        # Answer - log_probs = log P(token | preceding tokens), one float per
        #   position (always <= 0; closer to 0 = more confident). Pipeline:
        #     logits (B,S,V) -> drop last position [:, :-1] (it predicts positions
        #     1..S-1) -> log_softmax over vocab -> gather the value at the actually
        #     observed next token (labels = input_ids[:, 1:]).
        #   e.g. for ids [The, cat, sat] you get
        #     [ logP(cat | The), logP(sat | The,cat) ]  ~ [-2.1, -0.4].
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, :-1]                         # (B, S-1, V)
        labels = input_ids[:, 1:]                               # (B, S-1)
        log_p  = torch.log_softmax(logits.float(), dim=-1)
        return log_p.gather(-1, labels.unsqueeze(-1)).squeeze(-1)  # (B, S-1)

    def generate(self, input_ids, attention_mask=None, **kwargs):
        # Question - what does .generate function do and what is the return looking like?
        # Answer - autoregressive decoding: repeatedly forward the model, pick the
        #   next token (greedy or sampling per kwargs like temperature/top_p/
        #   max_new_tokens), append, repeat until EOS or the length cap. Returns a
        #   LongTensor (B, prompt_len + new_len) of token ids (the prompt is echoed
        #   back, followed by the continuation); decode with tokenizer.decode.
        #   NB: in this project real generation runs through vLLM (rollout.py) for
        #   speed; this method is the plain-HF fallback.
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
        # Question - what is FSDP? What does FSDP do in RL training?
        # Answer - FullyShardedDataParallel shards a model's parameters, gradients,
        #   and optimizer state across GPUs, so each GPU holds only 1/N of them and
        #   gathers full layers on the fly during forward/backward. It lets you
        #   train models too big for one GPU. Here the trainable actor & critic are
        #   FSDP-wrapped; the frozen ref/reward models are kept whole. (With 1 GPU
        #   FSDP falls back to NO_SHARD — just the wrapper, no real sharding.)
        self.value_head = nn.Linear(hidden_size, 1, bias=False, dtype=torch.bfloat16)
        # Question - What does this step nn.init.zeros_ do?
        # Answer - fills the weight tensor with zeros in-place. Starting the value
        #   head at 0 makes initial value estimates 0 — a neutral baseline that
        #   avoids injecting random advantage signal before the head has learned.
        nn.init.zeros_(self.value_head.weight)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return per-token value estimates."""
        outputs = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True
        )
        # Question - What does this hidden var look like? What does it represent? Show me some example
        # Answer - outputs.hidden_states[-1] is the LAST transformer layer's output,
        #   shape (B, S, H) where H = hidden_size (e.g. 896 for Qwen2.5-0.5B). It's
        #   the per-token contextual embedding that the LM head would normally turn
        #   into logits. The critic reuses it: value_head (H->1) maps each token's
        #   hidden vector to a scalar value estimate. Example shape: (1, 12, 896).
        hidden = outputs.hidden_states[-1]          # (B, S, H)
        values = self.value_head(hidden).squeeze(-1) # (B, S)
        return values


def _fsdp_wrap(model: nn.Module) -> FSDP:
    # Question - What does this MixedPrecision do?
    # Answer - tells FSDP which dtypes to use: params/activations in bf16
    #   (param_dtype) for speed/memory, the cross-GPU gradient all-reduce in fp32
    #   (reduce_dtype) for numerical stability, buffers in bf16. So compute is
    #   bf16 but gradient reduction stays accurate.
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.bfloat16,
    )
    # Question - What doe this functools.partial do here?
    # Answer - builds a new callable with some args pre-filled. It pre-binds
    #   transformer_layer_cls={...} onto transformer_auto_wrap_policy, yielding a
    #   one-arg policy(module) that FSDP can call to decide what to wrap. Like a
    #   lambda, but picklable.
    auto_wrap = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={_find_decoder_layer_cls(model)}, # use model name to find decode layer class
    )
    return FSDP(
        model,
        auto_wrap_policy=auto_wrap,
        mixed_precision=mp_policy,
        # Question - what does this ShardingStrategy.FULL_SHARD mean? Besides FULL_SHARD, are there any other strategies?
        # Answer - FULL_SHARD (= ZeRO-3) shards params + grads + optimizer state:
        #   max memory savings, most communication. Others:
        #     - SHARD_GRAD_OP (ZeRO-2): shard grads + optimizer, replicate params
        #     - NO_SHARD: plain DDP-like replication (auto-picked when world_size==1)
        #     - HYBRID_SHARD: full-shard within a node, replicate across nodes
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        # Question - what does this device_id control?
        # Answer - which CUDA device FSDP moves this rank's shard to and runs on.
        #   torch.cuda.current_device() is the GPU this process selected via
        #   torch.cuda.set_device(local_rank) — prevents everything piling onto cuda:0.
        device_id=torch.cuda.current_device(),
        # Question - what does this use_orig_params control?
        # Answer - when True, FSDP keeps the ORIGINAL nn.Parameter objects visible
        #   (flattened internally but exposed with their real names/shapes). That
        #   enables normal optimizers / param groups and — important here — a clean
        #   state_dict with original names, which the vLLM weight sync relies on.
        #   When False you'd only see opaque FlatParameters.
        use_orig_params=True,
    )


def init_models(model_name: str, device: torch.device):
    """
    Initialise all four models.
    Actor + Critic are wrapped with FSDP for training.
    Reference + Reward are frozen and kept on single GPU.
    """
    # Trainable models — FSDP sharded
    # Question - How does _fsdp_wrap work? Why actor and critic can be the object of FSDP?
    # Answer - _fsdp_wrap takes any nn.Module and returns it wrapped in FSDP, with
    #   an auto-wrap policy that makes each decoder layer its own sharded unit.
    #   ActorModel and CriticModel ARE nn.Modules, and FSDP wraps any nn.Module, so
    #   they qualify. ref/reward aren't wrapped because they're frozen — no grads or
    #   optimizer state to shard.
    actor  = _fsdp_wrap(ActorModel(model_name))
    critic = _fsdp_wrap(CriticModel(model_name))

    # Frozen reference model — same arch as actor, no grad
    ref_model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16
    ).to(device)
    # Question - why do we need ref_model.eval() here?
    # Answer - .eval() switches modules like dropout / LayerNorm to inference
    #   behavior (dropout off, norms use running stats) so the reference log-probs
    #   are deterministic and not perturbed by training-mode randomness. (This is
    #   separate from no_grad, which controls gradients.)
    ref_model.eval()
    # Question - why do we need a for loop here to freeze the gradient, instead of just using ref_model.requires_grad_(False)?
    # Answer - no real reason — they're equivalent. nn.Module.requires_grad_(False)
    #   internally loops over .parameters() and does exactly this. You could replace
    #   the loop with `ref_model.requires_grad_(False)`.
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Frozen reward model — classification head
    # Question - is there any concern to use the same Qwen Model as reward model? Should I better to use another base model?
    # Answer - yes, a concern. AutoModelForSequenceClassification on a base LM adds
    #   a RANDOMLY-INITIALIZED score head — untrained, so its rewards are meaningless
    #   until you train it (or load a real RM checkpoint). For real runs, use a
    #   reward model actually trained for your task/domain (often a separate,
    #   RM-tuned checkpoint). Same base architecture is fine; the point is the head
    #   must be trained. Reusing the actor's exact weights also risks reward-hacking
    #   correlation between policy and reward.
    # Question - what does num_labels=1 do?
    # Answer - makes the classification head output a single scalar per sequence
    #   (regression-style score) instead of multi-class logits — exactly what a
    #   scalar reward needs.
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=1, torch_dtype=torch.bfloat16
    ).to(device)
    reward_model.eval()
    for p in reward_model.parameters():
        p.requires_grad_(False)

    # Question - why do we need fetch Tokenizer from the same model?
    # Answer - each model has its own vocabulary and token<->id mapping; you must
    #   encode text with the SAME tokenizer the model was trained with, or the token
    #   ids won't correspond to anything the model understands. Same checkpoint =>
    #   matching tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # The sequence-classification head needs pad_token_id to find the last
    # real token when pooling over a padded batch; many base models leave it
    # unset, which crashes on batch size > 1. 
    # Question - can you show some examples to explain the above statement? what are pad_token_id, sequence-classification head and pooling over a padded batch?
    # Answer -
    #   - pad_token_id: to batch sequences of different lengths you PAD the short
    #     ones with a filler token up to the longest. pad_token_id is that filler's
    #     id.
    #   - sequence-classification head: a layer that produces ONE score per
    #     sequence (here a scalar reward), so it must reduce the whole sequence to a
    #     single position.
    #   - pooling over a padded batch: for decoder LMs the head reads the LAST
    #     NON-pad token of each row (the real end). To find it, it needs to know
    #     which id is padding (pad_token_id). If that's None and batch>1, it can't
    #     locate the real last token -> crash (the bug we hit).
    #   Example: ids [[The,cat,sat],[Hi,PAD,PAD]] with pad_token_id set -> the head
    #   reads scores from position 2 (row 0) and position 0 (row 1).
    if reward_model.config.pad_token_id is None:
        reward_model.config.pad_token_id = tokenizer.pad_token_id

    return actor, critic, ref_model, reward_model, tokenizer
