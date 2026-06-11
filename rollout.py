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
# Question - what is vLLM's EngineCore worker, trainer's TCPStore and C++ PG object? And why vLLM's internal process needs to inherit these env vars?
# Answer -
#   - EngineCore worker: the subprocess vLLM spawns to run the model (request
#     scheduling + the GPU worker holding weights / KV cache).
#   - TCPStore: a tiny key/value rendezvous server torchrun starts at
#     MASTER_ADDR:MASTER_PORT; torch.distributed ranks use it to find each other.
#   - C++ PG object: the ProcessGroup created by dist.init_process_group; it
#     caches its connection down in C++, so it keeps working even after we hide
#     the env vars here.
#   - The problem isn't that vLLM NEEDS these vars — it's that spawned processes
#     inherit the parent env by default, vLLM reads RANK/WORLD_SIZE/MASTER_* and
#     wrongly tries to join the trainer's rendezvous -> 600s hang. So we strip
#     them just around the LLM() call.
_TORCH_DIST_ENV = (
    "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
    "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_WORLD_SIZE",
    "MASTER_ADDR", "MASTER_PORT",
    "TORCHELASTIC_USE_AGENT_STORE", "TORCHELASTIC_RUN_ID",
)

# Question - what does contextmanager do here?
# Answer - @contextmanager turns a generator into a `with`-usable block: code
#   before `yield` runs on enter, code after (in the finally) runs on exit. Here
#   it pops the env vars, yields while LLM() is built, then ALWAYS restores them
#   — even if construction raises.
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
    # Question - what is collective_rpc? What are the implementation logic behind load_weights func?
    # Answer - collective_rpc is vLLM's "run this method/function on EVERY model
    #   worker" mechanism (one worker per tensor-parallel shard). We pass a
    #   function; vLLM invokes it as fn(worker, *args) on each worker. Inside,
    #   worker.get_model() returns the live vLLM model, and
    #   model.load_weights(iterable_of_(name, tensor)) copies each tensor into the
    #   matching parameter — handling vLLM's fused qkv / gate_up packing and tied
    #   embeddings — hot-swapping the policy weights without restarting the engine.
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
                # Question - if I only have one GPU in my machine, do we still need to config this tensor_parallel_size?
                # Answer - tensor_parallel_size = how many GPUs to split each
                #   layer across. With one GPU it must be 1 (which is what your
                #   runs pass). TP>1 only helps when a model is too big for one
                #   GPU, or to add throughput across multiple GPUs.
                tensor_parallel_size=tensor_parallel_size,
                # Question - what does this dtype control? Will the model consume less gpu memory if I use "bfloat8"?
                # Answer - dtype is the compute/storage precision of weights +
                #   activations. bf16 ~2 bytes/param. There is no "bfloat8" dtype;
                #   the 8-bit route is QUANTIZATION (fp8, or int8/int4 via
                #   GPTQ/AWQ), which does cut weight memory (~half for fp8, ~quarter
                #   for int4) at some accuracy cost — enabled via vLLM's
                #   quantization config, not this dtype field.
                dtype="bfloat16",
                # Question - what does trust_remote_code control?
                # Answer - lets HF/vLLM execute custom modeling code shipped inside
                #   the model repo (for architectures not built into the library).
                #   Convenient, but it runs code from that repo — only enable it for
                #   sources you trust.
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
        For each prompt generate `num_samples` independent responses. This is equal to the group_size.
        Returns list-of-lists: responses[i] = [r1, r2, ..., r_G] for prompt[i].
        """
        params = SamplingParams(
            n=num_samples,
            # Question - why do we need temperature here?
            # Answer - temperature scales the softmax before sampling and controls
            #   randomness/diversity: higher = more varied, lower = more greedy
            #   (0 = deterministic). GRPO needs DIFFERENT samples per prompt to get
            #   a spread of rewards to compare, so we sample with temperature>0
            #   (default 0.8) here.
            temperature=temperature,
            # Question - what does max_tokens control?
            # Answer - the maximum number of NEW tokens to generate per response
            #   (generation stops at EOS or this cap). It bounds response length /
            #   compute.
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
        # Question - explain this SamplingParams config to me
        # Answer - this call isn't really generating text; it's a cheap forward
        #   pass to SCORE tokens we already have:
        #     - temperature=0    : deterministic (we don't care about the new token)
        #     - max_tokens=1     : generate the bare minimum (1 throwaway token)
        #     - prompt_logprobs=1: the real ask — for each PROMPT token, return its
        #                          log-prob plus the top-1 alternative.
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
            # Question - show me some example of what does req.prompt_logprobs look like?
            # Answer - a list with one entry per prompt token (the first is None,
            #   since no token precedes the first), each entry a dict
            #   {token_id: Logprob}, where Logprob has .logprob / .rank /
            #   .decoded_token. e.g.:
            #     [ None,
            #       {1782: Logprob(logprob=-0.21, rank=1, decoded_token=' cat')},
            #       {7298: Logprob(logprob=-1.90, ...), 11: Logprob(logprob=-0.40, ...)} ]
            #   That's why we read lp.logprob below, not the Logprob object itself.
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
        # Question - can you show me what does state_dict look like? The weight should be large right (GB level), how does state_dict store it?
        # Answer - it's an OrderedDict mapping param name -> tensor, e.g.:
        #     {"backbone.model.embed_tokens.weight": Tensor(151936, 896),
        #      "backbone.model.layers.0.self_attn.q_proj.weight": Tensor(896, 896),
        #      ...}
        #   The tensors ARE the weights, so yes it is GB-scale for big models.
        #   Crucially, sync_weights_to_rollout gathered it with
        #   FullStateDictConfig(offload_to_cpu=True, rank0_only=True), so these
        #   full tensors live in rank-0 CPU RAM, not duplicated on the GPU.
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
        # Question - what do you mean by "Drop the engine", and "destroy the parallel groups"?
        # Answer -
        #   - "Drop the engine" = `del self.llm`: release the vLLM LLM object so
        #     Python/CUDA can free its GPU memory and vLLM runs its own cleanup.
        #   - "Destroy the parallel groups" = destroy_model_parallel(): tear down
        #     vLLM's internal tensor/pipeline-parallel ProcessGroups (the comms
        #     channels between TP workers). Wrapped in try/except because the
        #     trainer may already have torn down the global process group.
        del self.llm
        try:
            destroy_model_parallel()
        except (ValueError, AssertionError):
            pass
