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
    # Question - what does vf_coef do?
    # Answer - value-function loss coefficient: weights the critic's MSE loss
    #   (critic_loss = vf_coef * MSE). Balances how hard you train the value
    #   head relative to the policy.
    vf_coef:    float = 0.5,
    kl_coef:    float = 0.01,
    # Question - what does entropy_coef do?
    # Answer - weight on an entropy bonus that rewards keeping the policy's
    #   output distribution spread out, discouraging premature collapse onto one
    #   answer (encourages exploration). NB: declared here but not yet used in
    #   this step's loss.
    entropy_coef: float = 0.001,
):
    actor.train()
    critic.train()
    # Question - Are these loss the smaller, the better, even to nagtive infinite?
    # Answer - No. The policy (pg_loss) is a SURROGATE whose gradient points
    #   toward higher reward; its numeric value isn't something you drive to
    #   -inf. It sits near 0 and is noisy (can be + or -, as your step logs
    #   showed). The real success signal is reward going UP, not loss going down.
    #   Only the critic's MSE loss is genuinely smaller-is-better (toward 0).
    actor_loss_total  = 0.0
    critic_loss_total = 0.0

    for exp in batch:
        # Question - what does .unsqueeze(0).cuda() do?
        # Answer - unsqueeze(0) adds a batch dim: (S,) -> (1, S), because the
        #   model expects (batch, seq). .cuda() moves the tensor to the GPU.
        #   Net effect: a single-example batch living on the GPU.
        ids         = torch.cat([exp.prompt_ids, exp.response_ids]).unsqueeze(0).cuda()
        prompt_len  = exp.prompt_ids.shape[0]
        resp_len    = exp.response_ids.shape[0]
        # Question - why do we need mask?
        # Answer - attention_mask marks which positions are real (1) vs padding
        #   (0) so padded tokens don't affect attention or log-probs. This single
        #   un-padded sequence is all ones; the mask matters once you batch
        #   variable-length sequences together.
        mask        = torch.ones_like(ids)

        # ── Actor forward ──────────────────────────────────────────────────
        # Question - here why do we customize a function instead of calling rollout.get_log_probs?
        # Answer - they are two different policies. rollout.get_log_probs returns
        #   the OLD policy's log-probs (frozen vLLM snapshot at generation time),
        #   with NO gradients. _response_log_probs runs the CURRENT, trainable
        #   FSDP actor under autograd so we can backprop the PPO/GRPO ratio. It
        #   must go through actor(...) (FSDP.forward); calling actor.log_probs()
        #   directly bypassed FSDP's hooks and corrupted its state (the bug we fixed).
        new_log_probs = _response_log_probs(actor, ids, mask, prompt_len, resp_len)

        old_log_probs = exp.actor_log_probs.cuda()
        advantages    = exp.advantages.cuda()
        ref_log_probs = exp.ref_log_probs.cuda()

        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
        # policy gradient loss
        pg_loss = -torch.min(surr1, surr2).mean()

        # KL penalty: penalise divergence from frozen reference
        kl = (old_log_probs - ref_log_probs).mean()
        actor_loss = pg_loss + kl_coef * kl

        # Question - what does actor_opt.zero_grad() do?
        # Answer - clears (zeros) the .grad buffers from the previous step.
        #   PyTorch ACCUMULATES gradients by default, so you must reset before
        #   each backward() or grads from prior iterations would pile up.
        actor_opt.zero_grad()
        actor_loss.backward()
        # Question - explain what does torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0) and actor_opt.step() do?
        # Answer - clip_grad_norm_(params, 1.0) rescales gradients so their
        #   global L2 norm <= 1.0, preventing huge/unstable updates (gradient
        #   explosion). actor_opt.step() then applies the (clipped) gradients to
        #   update the parameters per the AdamW rule.
        # Question - what does actor_loss look like?
        # Answer - a scalar tensor, e.g. tensor(0.0732, grad_fn=<AddBackward0>),
        #   equal to pg_loss + kl_coef*kl. .item() extracts the Python float you
        #   see in the logs; it's small and noisy, swinging +/- across steps.
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        actor_opt.step()
        actor_loss_total += actor_loss.item()

        # ── Critic forward ─────────────────────────────────────────────────
        # Question - explain what do the followibg four lines of code do? what does values_full abd values look like?
        # Answer -
        #   line 1: critic predicts a value estimate for EVERY position -> (1, S),
        #           e.g. (1, 40).
        #   line 2: slice out just the response tokens' values -> (resp_len,), e.g. (28,).
        #   line 3: target return = advantage + old value baseline; .detach() so
        #           the regression target carries no gradient.
        #   line 4: MSE pulls the critic's predicted values toward those returns
        #           (scaled by vf_coef). The critic thus learns to predict the
        #           return at each response token.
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
