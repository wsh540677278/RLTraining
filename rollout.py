"""
Rollout engine: wraps vLLM for fast token generation and log-prob computation.
Exposes weight update so the trainer can push fresh actor weights after each epoch.
"""
import torch
from typing import List, Tuple
from vllm import LLM, SamplingParams
from vllm.model_executor.parallel_utils.parallel_state import destroy_model_parallel


class RolloutEngine:
    def __init__(self, model_name: str, tensor_parallel_size: int = 4):
        self.model_name = model_name
        self.tp_size    = tensor_parallel_size
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            dtype="bfloat16",
            trust_remote_code=True,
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
            # prompt_logprobs is a list of dicts, one per prompt token
            per_token = [
                max(d.values()) if d else 0.0
                for d in (req.prompt_logprobs or [])
            ]
            log_probs.append(torch.tensor(per_token, dtype=torch.float32))
        return log_probs

    def update_weights(self, state_dict: dict):
        """
        Push updated actor weights into the vLLM engine in-place.
        Called after each training epoch; avoids restarting the engine process.
        """
        # vLLM ≥0.4 exposes collective_rpc / wake_up for weight updates
        self.llm.llm_engine.model_executor.collective_rpc(
            "load_weights", kwargs={"weights": state_dict.items()}
        )

    def shutdown(self):
        destroy_model_parallel()
        del self.llm
