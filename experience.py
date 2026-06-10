"""
Experience dataclass, replay buffer, GAE, and GRPO advantage computation.
"""
import random
import torch
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Experience:
    prompt_ids:      torch.Tensor   # (S_prompt,)
    response_ids:    torch.Tensor   # (S_response,)
    reward:          float
    actor_log_probs: torch.Tensor   # (S_response,)  — from rollout engine at generation time
    ref_log_probs:   torch.Tensor   # (S_response,)  — from frozen reference model
    values:          Optional[torch.Tensor] = None  # (S_response,) — critic, None for GRPO
    advantages:      Optional[torch.Tensor] = None  # (S_response,)


# ── Advantage computation ─────────────────────────────────────────────────────

def compute_gae(
    rewards: List[float],
    values:  torch.Tensor,         # (T,)  critic estimates, T = response length
    gamma:   float = 1.0,
    lam:     float = 0.95,
) -> torch.Tensor:
    """
    Generalised Advantage Estimation.
    rewards is a sparse list: only the final step has the terminal reward;
    all intermediate rewards are 0 (standard for token-level RL).

    Question - show me some example of how does GAE calculate?
    Answer - GAE blends multi-step rewards with the critic's value baseline.
      Walk backward over the response; for each token t:
        delta_t = r_t + gamma*V(t+1) - V(t)         # one-step TD error
        gae_t   = delta_t + gamma*lam*gae_{t+1}      # discounted sum of future deltas
      Example: gamma=1.0, lam=0.95, T=3, terminal reward 1.0 (reward_tensor=[0,0,1]),
      critic values=[0.2, 0.5, 0.8]:
        t=2: delta = 1.0 + 1.0*0   - 0.8 = 0.20 ; gae = 0.20            -> adv[2]=0.20
        t=1: delta = 0.0 + 1.0*0.8 - 0.5 = 0.30 ; gae = 0.30+0.95*0.20  -> adv[1]=0.49
        t=0: delta = 0.0 + 1.0*0.5 - 0.2 = 0.30 ; gae = 0.30+0.95*0.49  -> adv[0]=0.766
      Intuition: lam->1 trusts the summed real rewards (low bias, high variance);
      lam->0 trusts the critic's one-step estimate (high bias, low variance).
    """
    T = values.shape[0]
    advantages = torch.zeros(T, dtype=torch.float32)
    gae = 0.0
    next_value = 0.0
    reward_tensor = torch.zeros(T)
    reward_tensor[-1] = rewards[-1]          # terminal reward at last token

    for t in reversed(range(T)):
        delta = reward_tensor[t] + gamma * next_value - values[t].item()
        gae   = delta + gamma * lam * gae
        advantages[t] = gae
        next_value = values[t].item()
    return advantages


def compute_grpo_advantages(rewards: List[float]) -> torch.Tensor:
    """
    Group-Relative Policy Optimisation: advantage = (r - mean) / (std + ε).
    No critic needed — advantages are computed over the G samples for one prompt.
    """
    t = torch.tensor(rewards, dtype=torch.float32)
    return (t - t.mean()) / (t.std() + 1e-8)


# ── Replay buffer ─────────────────────────────────────────────────────────────
# Sample training data for trainer
class ExperienceBuffer:
    def __init__(self, maxlen: int = 4096):
        self.buffer: List[Experience] = []
        self.maxlen = maxlen

    def add(self, exp: Experience):
        if len(self.buffer) >= self.maxlen:
            self.buffer.pop(0)
        self.buffer.append(exp)

    def sample(self, batch_size: int) -> List[Experience]:
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self):
        return len(self.buffer)
