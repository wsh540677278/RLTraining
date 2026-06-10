"""
PPO and GRPO training steps + FSDP → vLLM weight synchronisation.
"""
import torch
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig
from typing import List

from experience import Experience
from rollout import RolloutEngine


def _response_log_probs(actor, ids, mask, prompt_len, resp_len):
    """Per-token log-probs for the response slice.

    Must call the actor through FSDP.forward (``actor(...)``) rather than the
    custom ``actor.log_probs`` method: a custom method bypasses FSDP's
    pre/post-forward hooks, so the root FSDP never runs lazy-init and the
    nested units flag themselves as ``_is_root``. That corrupts FSDP's tree and
    crashes the later state_dict() in sync_weights_to_rollout.
    """
    logits = actor(ids, mask).logits                       # (1, S, V)
    log_p  = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    labels = ids[:, 1:]
    full   = log_p.gather(-1, labels.unsqueeze(-1)).squeeze(-1)   # (1, S-1)
    return full[0, prompt_len - 1:prompt_len - 1 + resp_len]


# ── PPO ───────────────────────────────────────────────────────────────────────

def ppo_train_step(
    actor,
    critic,
    batch:      List[Experience],
    actor_opt:  torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    clip_eps:   float = 0.2,
    vf_coef:    float = 0.5,
    kl_coef:    float = 0.01,
    entropy_coef: float = 0.001,
):
    actor.train()
    critic.train()
    actor_loss_total  = 0.0
    critic_loss_total = 0.0

    for exp in batch:
        ids         = torch.cat([exp.prompt_ids, exp.response_ids]).unsqueeze(0).cuda()
        prompt_len  = exp.prompt_ids.shape[0]
        resp_len    = exp.response_ids.shape[0]
        mask        = torch.ones_like(ids)

        # ── Actor forward ──────────────────────────────────────────────────
        new_log_probs = _response_log_probs(actor, ids, mask, prompt_len, resp_len)

        old_log_probs = exp.actor_log_probs.cuda()
        advantages    = exp.advantages.cuda()
        ref_log_probs = exp.ref_log_probs.cuda()

        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
        pg_loss = -torch.min(surr1, surr2).mean()

        # KL penalty: penalise divergence from frozen reference
        kl = (old_log_probs - ref_log_probs).mean()
        actor_loss = pg_loss + kl_coef * kl

        actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        actor_opt.step()
        actor_loss_total += actor_loss.item()

        # ── Critic forward ─────────────────────────────────────────────────
        values_full = critic(ids, mask)                           # (1, S)
        values      = values_full[0, prompt_len-1:prompt_len-1+resp_len]
        returns     = (advantages + exp.values.cuda()).detach()
        critic_loss = vf_coef * F.mse_loss(values, returns)

        critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        critic_opt.step()
        critic_loss_total += critic_loss.item()

    n = len(batch)
    return {"actor_loss": actor_loss_total / n, "critic_loss": critic_loss_total / n}


# ── GRPO ──────────────────────────────────────────────────────────────────────

def grpo_train_step(
    actor,
    batch:     List[Experience],
    actor_opt: torch.optim.Optimizer,
    clip_eps:  float = 0.2,
    kl_coef:   float = 0.01,
):
    """
    GRPO: no critic — advantages are group-relative scalars already stored in
    exp.advantages (one value broadcast across the response).
    """
    actor.train()
    total_loss = 0.0

    for exp in batch:
        ids        = torch.cat([exp.prompt_ids, exp.response_ids]).unsqueeze(0).cuda()
        prompt_len = exp.prompt_ids.shape[0]
        resp_len   = exp.response_ids.shape[0]
        mask       = torch.ones_like(ids)

        new_log_probs = _response_log_probs(actor, ids, mask, prompt_len, resp_len)

        old_log_probs = exp.actor_log_probs.cuda()
        ref_log_probs = exp.ref_log_probs.cuda()
        adv           = exp.advantages.cuda()                   # scalar broadcast

        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
        pg_loss = -torch.min(surr1, surr2).mean()

        kl = (old_log_probs - ref_log_probs).mean()
        loss = pg_loss + kl_coef * kl

        actor_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        actor_opt.step()
        total_loss += loss.item()

    return {"actor_loss": total_loss / len(batch)}


# ── Weight sync: FSDP actor → vLLM rollout engine ────────────────────────────

def sync_weights_to_rollout(actor: FSDP, rollout_engine: RolloutEngine):
    """
    Collect full sharded state dict on CPU (avoids OOM on large models),
    then push to the vLLM engine via collective_rpc.

    Strategy:
      1. FSDP.state_dict_type(FULL_STATE_DICT, offload_to_cpu=True)
         — gathers all shards onto rank-0 CPU without duplicating on GPU
      2. rollout_engine.update_weights() pushes the dict into vLLM workers
         via vLLM's in-process weight-update RPC
    """
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(actor, StateDictType.FULL_STATE_DICT, cfg):
        state_dict = actor.state_dict()

    # Only rank 0 has the full dict; broadcast signal to other ranks
    if torch.distributed.get_rank() == 0:
        rollout_engine.update_weights(state_dict)
    torch.distributed.barrier()
