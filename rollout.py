"""
Rollout engine: wraps vLLM for fast token generation and log-prob computation.
Exposes weight update so the trainer can push fresh actor weights after each epoch.
"""
import os
import torch
from typing import List, Tuple
from contextlib import contextmanager
from vllm import LLM, SamplingParams
from vllm.distributed import destroy_model_parallel


# Env vars torchrun/torch-elastic inject into the trainer process. vLLM spawns
# its EngineCore worker with the 'spawn' start method, which inherits these and
# makes vLLM's internal process group try to join the *trainer's* TCPStore
# rendezvous — hanging for the full 600s connect timeout. We hide them only
# while the engine is built; the trainer's process group is already initialised
# and lives in the C++ PG object, so it is unaffected.
_TORCH_DIST_ENV = (
    "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
    "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_WORLD_SIZE",
    "MASTER_ADDR", "MASTER_PORT",
    "TORCHELASTIC_USE_AGENT_STORE", "TORCHELASTIC_RUN_ID",
)


@contextmanager
def _hide_torch_dist_env():
    saved = {k: os.environ.pop(k) for k in _TORCH_DIST_ENV if k in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def _load_weights_into_worker(worker, named_weights):
    """Runs inside each vLLM worker (via collective_rpc): load fresh weights
    into the live model. `worker` is supplied by vLLM as the first argument."""
    model = worker.get_model()
    model.load_weights(named_weights)


class RolloutEngine:
    def __init__(
        self,
        model_name: str,
        tensor_parallel_size: int = 4,
        gpu_memory_utilization: float = 0.3,
    ):
        self.model_name = model_name
        self.tp_size    = tensor_parallel_size
        # Run the V1 engine in-process (no EngineCore subprocess) so weight-sync
        # via collective_rpc hands the worker the *real* tensors. Across a
        # process boundary vLLM msgpack-serializes rpc args and silently turns
        # tensors into nested lists, which breaks model.load_weights.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        # collective_rpc(callable) ships a Python function to the worker, which
        # vLLM only allows under the pickle-based serializer. Safe here: trusted
        # single-node engine sending only our own weight-load fn.
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        with _hide_torch_dist_env():
            self.llm = LLM(
                model=model_name,
                tensor_parallel_size=tensor_parallel_size,
                dtype="bfloat16",
                trust_remote_code=True,
                # HybridEngine: trainer (actor/critic/ref/reward) shares this
                # GPU, so cap vLLM's share instead of the 0.9 default that
                # would reserve ~72 GB of KV cache and starve the trainer.
                # By dropping it to 0.3:
                # - vLLM takes ~24 GB (plenty of KV cache for a tiny 0.5 B model + short sequences).
                # - ~55 GB is left free for the training models to share the same GPU.
                # Trade-offs
                # - Lower value → smaller KV cache → fewer concurrent sequences / shorter max context vLLM can handle before it has to queue or preempt requests.
                #   Too low and vLLM may refuse to start (can't fit even one sequence).
                # - Higher value → bigger KV cache, higher rollout throughput — but risks starving anything else on the GPU.
                gpu_memory_utilization=gpu_memory_utilization,
            )

    def generate(
        self,
        prompts:     List[str],
        num_samples: int   = 8,
        temperature: float = 0.8,
        max_new_tokens: int = 512,
    ) -> List[List[str]]:
        """
        For each prompt generate `num_samples` independent responses.
        Returns list-of-lists: responses[i] = [r1, r2, ..., r_G] for prompt[i].
        """
        params = SamplingParams(
            n=num_samples,
            temperature=temperature,
            max_tokens=max_new_tokens,
        )
        outputs = self.llm.generate(prompts, params)
        return [[o.text for o in req.outputs] for req in outputs]

    def get_log_probs(
        self,
        prompts:   List[str],
        responses: List[str],
    ) -> torch.Tensor:
        """
        Compute per-token log-probs for (prompt, response) pairs.
        Returns a ragged list of tensors (one per pair).
        Uses vLLM's built-in log-prob mode to avoid a separate forward pass.
        """
        params = SamplingParams(
            temperature=0,
            max_tokens=1,             # we only need the prompt log-probs
            prompt_logprobs=1,
        )
        full_texts = [p + r for p, r in zip(prompts, responses)]
        outputs = self.llm.generate(full_texts, params)
        log_probs = []
        for req in outputs:
            # prompt_logprobs is a list of dicts {token_id: Logprob}, one per
            # prompt token. Logprob is an object, so compare on its .logprob.
            per_token = [
                max(lp.logprob for lp in d.values()) if d else 0.0
                for d in (req.prompt_logprobs or [])
            ]
            log_probs.append(torch.tensor(per_token, dtype=torch.float32))
        return log_probs

    def update_weights(self, state_dict: dict):
        """
        Push updated actor weights into the vLLM engine in-place.
        Called after each training step; avoids restarting the engine process.

        The trainer hands us a full HF state dict whose keys are prefixed with
        ``backbone.`` (ActorModel wraps the HF model as ``self.backbone``).
        vLLM's ``model.load_weights`` expects bare HF names (``model.*`` /
        ``lm_head.*``), so strip the prefix and stream the named tensors into
        every worker via collective_rpc.
        """
        named_weights = [
            (name[len("backbone."):] if name.startswith("backbone.") else name,
             tensor)
            for name, tensor in state_dict.items()
        ]
        self.llm.collective_rpc(_load_weights_into_worker, args=(named_weights,))

    def shutdown(self):
        # Drop the engine first so vLLM runs its own teardown, then best-effort
        # destroy the parallel groups. This may run after the trainer already
        # tore down the default process group, so don't let cleanup errors
        # (e.g. "Invalid process group specified") crash an otherwise-finished run.
        del self.llm
        try:
            destroy_model_parallel()
        except (ValueError, AssertionError):
            pass
