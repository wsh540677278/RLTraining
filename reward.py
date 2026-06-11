"""
Reward server: supports both verifiable rewards (math/code) and neural RM scoring.
"""
import re
import torch
from typing import List, Optional
from transformers import AutoTokenizer


class RewardServer:
    def __init__(
        self,
        reward_model=None,
        tokenizer: Optional[AutoTokenizer] = None,
        mode: str = "neural",           # "neural" | "verifiable" | "hybrid"
        device: Optional[torch.device] = None,
    ):
        self.reward_model = reward_model
        self.tokenizer    = tokenizer
        self.mode         = mode
        self.device       = device or torch.device("cuda")

    # ── Verifiable reward ─────────────────────────────────────────────────────

    def _extract_answer(self, text: str) -> Optional[str]:
        """Pull out boxed or final numeric answer from model output."""
        # LaTeX \boxed{...}
        m = re.search(r"\\boxed\{([^}]+)\}", text)
        if m:
            return m.group(1).strip()
        # "The answer is X"
        m = re.search(r"[Tt]he answer is[:\s]+([^\n.]+)", text)
        if m:
            return m.group(1).strip()
        return None

    def _verifiable_score(self, response: str, ground_truth: str) -> float:
        pred = self._extract_answer(response)
        if pred is None:
            return 0.0
        try:
            return 1.0 if float(pred) == float(ground_truth) else 0.0
        except ValueError:
            return 1.0 if pred.lower() == ground_truth.lower() else 0.0

    # ── Neural RM ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _neural_score(self, prompts: List[str], responses: List[str]) -> List[float]:
        texts = [p + r for p, r in zip(prompts, responses)]
        enc   = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=2048
        ).to(self.device)
        # Question - what does .logits.squeeze(-1) do? What does logits look like?
        # Answer - the sequence-classification model returns logits of shape
        #   (B, num_labels). With num_labels=1 that's (B, 1); squeeze(-1) drops
        #   the trailing size-1 dim -> (B,), one scalar reward per sequence.
        #   e.g. tensor([[0.7],[-1.2]]) -> tensor([0.7, -1.2]).
        logits = self.reward_model(**enc).logits.squeeze(-1)  # (B,)
        # Question - why doe we need a List[float] instead of just a float?
        # Answer - score() is batched: it scores B (prompt, response) pairs at
        #   once, so it returns B floats (one per pair). .tolist() turns the
        #   (B,) tensor into a Python list. A single float would cover only one pair.
        return logits.float().tolist()

    # ── Public API ────────────────────────────────────────────────────────────

    def score(
        self,
        prompts:      List[str],
        responses:    List[str],
        ground_truth: Optional[List[str]] = None,
    ) -> List[float]:
        """Return a scalar reward per (prompt, response) pair."""
        if self.mode == "verifiable":
            assert ground_truth is not None, "ground_truth required for verifiable mode"
            return [
                self._verifiable_score(r, gt)
                for r, gt in zip(responses, ground_truth)
            ]
        if self.mode == "neural":
            return self._neural_score(prompts, responses)
        # hybrid: verifiable when ground truth available, neural fallback
        rewards = []
        for i, (p, r) in enumerate(zip(prompts, responses)):
            if ground_truth and ground_truth[i] is not None:
                rewards.append(self._verifiable_score(r, ground_truth[i]))
            else:
                rewards.append(self._neural_score([p], [r])[0])
        return rewards
