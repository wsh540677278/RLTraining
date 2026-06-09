"""
Main RL training loop — supports both PPO and GRPO.

Usage:
  torchrun --nproc_per_node=8 train.py \
    --model meta-llama/Llama-3-8B-Instruct \
    --algo grpo \
    --num_steps 1000 \
    --group_size 8
"""
import os
import argparse
import logging
import torch
import torch.distributed as dist
from torch.optim import AdamW
from pathlib import Path

from models import init_models
from rollout import RolloutEngine
from reward import RewardServer
from experience import Experience, ExperienceBuffer, compute_gae, compute_grpo_advantages
from trainer import ppo_train_step, grpo_train_step, sync_weights_to_rollout

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

CHECKPOINT_DIR = Path(os.getenv("CHECKPOINT_DIR", "/checkpoints/rl"))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",       default="meta-llama/Llama-3-8B-Instruct")
    p.add_argument("--algo",        default="grpo", choices=["ppo", "grpo"])
    p.add_argument("--num_steps",   type=int,   default=1000)
    p.add_argument("--group_size",  type=int,   default=8,   help="G samples per prompt (GRPO)")
    p.add_argument("--batch_size",  type=int,   default=16,  help="prompts per step")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--lr",          type=float, default=1e-6)
    p.add_argument("--kl_coef",     type=float, default=0.01)
    p.add_argument("--clip_eps",    type=float, default=0.2)
    p.add_argument("--sync_every",  type=int,   default=1,   help="sync weights every N steps")
    p.add_argument("--save_every",  type=int,   default=100)
    p.add_argument("--tp_size",     type=int,   default=4,   help="vLLM tensor-parallel size")
    p.add_argument("--reward_mode", default="verifiable", choices=["verifiable","neural","hybrid"])
    return p.parse_args()


def load_prompts():
    """Stub: replace with your dataset loader."""
    return [
        "Solve: What is 234 * 17?",
        "Prove that sqrt(2) is irrational.",
        "Write a Python function to reverse a linked list.",
    ] * 500


def train_rl(args):
    dist.init_process_group("nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    rank = dist.get_rank()
    log.info(f"[rank {rank}] Initialising models …")

    actor, critic, ref_model, reward_model, tokenizer = init_models(args.model, device)

    actor_opt  = AdamW(actor.parameters(),  lr=args.lr, weight_decay=0.01)
    critic_opt = AdamW(critic.parameters(), lr=args.lr, weight_decay=0.01) if args.algo == "ppo" else None

    # Rollout engine runs on a separate vLLM process group (rank 0 only for simplicity)
    rollout = RolloutEngine(args.model, tensor_parallel_size=args.tp_size) if rank == 0 else None

    reward_server = RewardServer(
        reward_model=reward_model,
        tokenizer=tokenizer,
        mode=args.reward_mode,
        device=device,
    )

    buffer    = ExperienceBuffer(maxlen=8192)
    prompts   = load_prompts()
    prompt_idx = 0

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    for step in range(1, args.num_steps + 1):
        # ── Sample prompts ────────────────────────────────────────────────
        batch_prompts = []
        for _ in range(args.batch_size):
            batch_prompts.append(prompts[prompt_idx % len(prompts)])
            prompt_idx += 1

        # ── Generate responses (rollout engine on rank 0) ─────────────────
        if rank == 0:
            responses_grouped = rollout.generate(
                batch_prompts,
                num_samples=args.group_size,
                max_new_tokens=args.max_new_tokens,
            )
        else:
            responses_grouped = None
        # Broadcast to all ranks
        dist.barrier()

        # ── Compute rewards and advantages ────────────────────────────────
        for i, prompt in enumerate(batch_prompts):
            responses = responses_grouped[i] if rank == 0 else [""] * args.group_size

            if rank == 0:
                rewards = reward_server.score(
                    [prompt] * args.group_size,
                    responses,
                )
            else:
                rewards = [0.0] * args.group_size

            if args.algo == "grpo":
                advantages_scalar = compute_grpo_advantages(rewards)  # (G,)
            else:
                advantages_scalar = None

            for g, (response, reward) in enumerate(zip(responses, rewards)):
                # Tokenise
                prompt_ids   = tokenizer.encode(prompt,   return_tensors="pt")[0]
                response_ids = tokenizer.encode(response, return_tensors="pt", add_special_tokens=False)[0]

                # Actor log-probs (old policy — from rollout engine)
                if rank == 0:
                    old_lp_list = rollout.get_log_probs([prompt], [response])
                    old_lp = old_lp_list[0][len(prompt_ids)-1:]  # response slice
                    if old_lp.shape[0] < response_ids.shape[0]:
                        pad = torch.zeros(response_ids.shape[0] - old_lp.shape[0])
                        old_lp = torch.cat([old_lp, pad])
                    old_lp = old_lp[:response_ids.shape[0]]
                else:
                    old_lp = torch.zeros(response_ids.shape[0])

                # Reference log-probs
                with torch.no_grad():
                    full_ids = torch.cat([prompt_ids, response_ids]).unsqueeze(0).to(device)
                    ref_lp_full = ref_model(full_ids).logits
                    ref_lp_full = torch.log_softmax(ref_lp_full[:, :-1].float(), dim=-1)
                    labels_shift = full_ids[:, 1:]
                    ref_lp = ref_lp_full.gather(-1, labels_shift.unsqueeze(-1)).squeeze(-1)
                    ref_lp = ref_lp[0, len(prompt_ids)-1:len(prompt_ids)-1+len(response_ids)].cpu()

                if args.algo == "grpo":
                    adv_val = advantages_scalar[g].item()
                    adv_tensor = torch.full((len(response_ids),), adv_val)
                    exp = Experience(
                        prompt_ids=prompt_ids,
                        response_ids=response_ids,
                        reward=reward,
                        actor_log_probs=old_lp,
                        ref_log_probs=ref_lp,
                        advantages=adv_tensor,
                    )
                else:
                    # PPO: need critic values + GAE
                    with torch.no_grad():
                        vals = critic(full_ids, torch.ones_like(full_ids))
                        vals = vals[0, len(prompt_ids)-1:len(prompt_ids)-1+len(response_ids)].cpu()
                    adv = compute_gae([reward], vals)
                    exp = Experience(
                        prompt_ids=prompt_ids,
                        response_ids=response_ids,
                        reward=reward,
                        actor_log_probs=old_lp,
                        ref_log_probs=ref_lp,
                        values=vals,
                        advantages=adv,
                    )
                buffer.add(exp)

        # ── Training step ─────────────────────────────────────────────────
        mini_batch = buffer.sample(args.batch_size * args.group_size)
        if args.algo == "grpo":
            metrics = grpo_train_step(actor, mini_batch, actor_opt,
                                      clip_eps=args.clip_eps, kl_coef=args.kl_coef)
        else:
            metrics = ppo_train_step(actor, critic, mini_batch, actor_opt, critic_opt,
                                     clip_eps=args.clip_eps, kl_coef=args.kl_coef)

        if rank == 0:
            log.info(f"step {step:4d}  " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

        # ── Sync weights to rollout engine ────────────────────────────────
        if step % args.sync_every == 0:
            sync_weights_to_rollout(actor, rollout)

        # ── Checkpoint ────────────────────────────────────────────────────
        if rank == 0 and step % args.save_every == 0:
            ckpt_path = CHECKPOINT_DIR / f"step_{step:06d}.pt"
            torch.save({"step": step, "actor": actor.state_dict()}, ckpt_path)
            log.info(f"Checkpoint saved → {ckpt_path}")

    dist.destroy_process_group()
    if rank == 0 and rollout:
        rollout.shutdown()


if __name__ == "__main__":
    args = parse_args()
    train_rl(args)
