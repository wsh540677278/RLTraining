# RLTraining — Kubernetes Deployment Guide

This is a plyground repository to learn how to run RL post-training for LLM.

## Choose a Running Env

```
  ┌─────────────┬────────────┬────────────────────┬──────────────────┬─────────────────┐
  │  Platform   │ On-demand  │   Spot/Community   │    K8s Native    │  Multi-node IB  │
  ├─────────────┼────────────┼────────────────────┼──────────────────┼─────────────────┤
  │ Vast.ai     │ $0.90–1.50 │ ✓ (marketplace)    │ No               │ No              │
  ├─────────────┼────────────┼────────────────────┼──────────────────┼─────────────────┤
  │ RunPod      │ $1.99–2.49 │ ✓ ($1.00–1.50)     │ Yes (RunPod K8s) │ Limited         │
  ├─────────────┼────────────┼────────────────────┼──────────────────┼─────────────────┤
  │ Lambda Labs │ $3.29–4.29 │ Limited            │ Partial          │ No              │
  ├─────────────┼────────────┼────────────────────┼──────────────────┼─────────────────┤
  │ CoreWeave   │ $4.25–6.16 │ Reserved (–60%)    │ Best             │ Yes (IB)        │
  ├─────────────┼────────────┼────────────────────┼──────────────────┼─────────────────┤
  │ GKE (A3/A2) │ $2.46–4.10 │ ✓ Spot (–65%)      │ Managed          │ Yes (GPUDirect) │
  ├─────────────┼────────────┼────────────────────┼──────────────────┼─────────────────┤
  │ Modal       │ ~$3.95     │ Per-second billing │ No (serverless)  │ No              │
  └─────────────┴────────────┴────────────────────┴──────────────────┴─────────────────┘
```

We can choose RunPod to start as it is cheap and support k8s customization (compared with GKE using managed k8s).

How to ssh into the Pod?

1. go to [https://console.runpod.io/pods](https://console.runpod.io/pods) and find the ip and port from here - SSH over exposed TCP. The example is like `ssh root@216.81.245.7 -p 43956 -i ~/.ssh/id_ed25519`
2. When you spin up a new pod next time, update the IP and port in ~/.ssh/config: `code ~/.ssh/config`, update the IP and port
3. run `ssh runpod` to start;
4. Or you can spin up from cursor by a. Cmd+Shift+P → type "Remote-SSH: Connect to Host"
  b. Select runpod (Cursor reads your ~/.ssh/config automatically)

## Architecture Overview

```
┌─────────── Trainer Pod (FSDP, 8×H100 per node) ──────────────┐
│  Actor  (FSDP sharded across 8 GPUs)  ←── PPO / GRPO loss    │
│  Critic (FSDP sharded across 8 GPUs)  ←── value loss (PPO)   │
│  Ref model   (frozen, single GPU)                              │
│  Reward model (frozen, single GPU)                             │
└───────────────────────┬───────────────────────────────────────┘
                        │  sync_weights_to_rollout()
                        │  FSDP gather → CPU pinned → IB → vLLM HBM
                        ▼
┌─────────── Rollout Pod (vLLM TP=4, 4×H100) ──────────────────┐
│  generate(prompts, G=8)        →  responses                    │
│  get_log_probs(prompt, response) →  old π log-probs            │
└───────────────────────────────────────────────────────────────┘
```

Weight sync uses `FSDP.state_dict_type(FULL_STATE_DICT, offload_to_cpu=True)` —
gathers all shards once on CPU (no GPU OOM), then pushes to vLLM workers via
`collective_rpc("load_weights")`. Zero engine restarts.

---

## Project Layout

```
RLTraining/
├── models.py            # Actor (FSDP), Critic (FSDP), frozen Ref + RM
├── rollout.py           # vLLM wrapper — generate, log_probs, update_weights
├── reward.py            # verifiable / neural / hybrid reward scoring
├── experience.py        # Experience dataclass, GAE, GRPO advantages, buffer
├── trainer.py           # ppo_train_step, grpo_train_step, sync_weights_to_rollout
├── train.py             # main torchrun entry point
├── Dockerfile
├── requirements.txt
└── k8s/
    ├── namespace.yaml
    ├── pvc.yaml             # shared EFS/NFS checkpoint + HF cache volumes
    ├── configmap.yaml       # all hyperparams as env vars
    ├── secret.yaml          # HF_TOKEN (never commit real values)
    ├── trainer-job.yaml     # PyTorchJob — 2 nodes × 8 H100
    └── rollout-service.yaml # optional async vLLM Deployment + ClusterIP
```

---

## Prerequisites

### Dependency

- pip install vllm transformers accelerate sentencepiece protobuf
- source /workspace/RLTraining/.env

### Install Claude Code for Debugging

curl -fsSL [https://deb.nodesource.com/setup_22.x](https://deb.nodesource.com/setup_22.x) | bash -
apt-get install -y nodejs

npm install -g @anthropic-ai/claude-code

claude --version

export ANTHROPIC_API_KEY=sk-ant-...
claude

### Basic Tests

- nvidia-smi
- python -c "from vllm import LLM; print('vLLM OK')"

### Start the training with raw train.py

Run single-GPU training (tp_size=1 disables tensor parallelism in vLLM)

```
  torchrun --standalone \
    --nproc_per_node=1 \
    train.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --algo grpo \
    --tp_size 1 \
    --batch_size 4 \
    --group_size 2 \
    --num_steps 5

  Expected output:
  2026-06-09 ... INFO [rank 0] Initialising models …
  2026-06-09 ... INFO step    1  policy_loss=0.1234  kl=0.0012  reward_mean=0.4200
```

- Switch from Llama 8B to Qwen 0.5B - The script also loads four copies of the model (actor, critic, ref, reward) via init_models, plus a full vLLM engine of the same model — on a single 80GB A100. With a real 8B model that's ~5×8B in memory and will OOM.
- tp_size=1 disables tensor parallelism in vLLM
- batch_size — prompts per step
- group_size - generate G responses for the same prompt, rank them by reward, use the relative ranking as the advantage signal.
- One step = one full cycle of rollout → reward → train

## Knowledge

## Improvements

1. The control flow is just sequential Python. While vLLM generates, the training models sit idle in memory (and vice versa). That sync_weights_to_rollout step is the closest thing to a "switch": after each optimizer update, fresh actor weights get copied into the already-loaded vLLM engine (via the collective_rpc("load_weights", ...) call you saw in rollout.py).
  **Improvement**: The more memory-efficient single-GPU pattern that production RL frameworks use is **sleep/wake_up**: vLLM offloads its weights+KV cache to CPU (orfrees them) during the training phase, then reloads before the next rollout — genuinely time-sharing the GPU. This codebase does not do that; it just keeps everything resident. For your 0.5 B smoke test that's fine, but if you scaled this exact code to an 8 B model on one GPU, the co-resident approach would OOM, and you'd need that sleep/wake offloading (or vLLM's enable_sleep_mode) to make it fit.
2. train.py/load_prompts() use hardcoded fake data to post-training LLM, improve it with the real match/code data.
3. Reward function - _verifiable_score seems not generalized. **Improvement**: check and replace into what reward function DeepSeek R1 use for math and coding questions.



## How to deploy to a k8s cluster not runPod (You can stop reading from here if you run it on runPod)

The k8s folder is mostly usable as a template, but not deployable in runPod as-is.

### Install kubeflow training-operator (provides `PyTorchJob` CRD)

```bash
kubectl apply -k \
  "github.com/kubeflow/training-operator/manifests/overlays/standalone?ref=v1.7.0"

# Verify CRD is registered
kubectl get crd pytorchjobs.kubeflow.org
```

### Verify GPU nodes are labelled

```bash
# GKE
kubectl get nodes -l cloud.google.com/gke-accelerator=nvidia-h100-80gb

# AWS EKS
kubectl get nodes -l node.kubernetes.io/instance-type=p4d.24xlarge

# Azure AKS
kubectl get nodes -l accelerator=nvidia-a100
```

### Check NVIDIA device plugin is running

```bash
kubectl get daemonset nvidia-device-plugin-daemonset -n kube-system
```

---

## Step 2 — Build and Push Image

```bash
cd /Users/shihaowang/Workspace/RLTraining

docker build -t your-registry/rl-training:latest .
docker push your-registry/rl-training:latest
```

> Replace `your-registry` with your ECR / GCR / ACR / DockerHub registry path.
> Update the `image:` field in `k8s/trainer-job.yaml` and `k8s/rollout-service.yaml` to match.

---

## Step 3 — Apply K8s Resources

Apply in order — each resource depends on the ones above it.

```bash
# 1. Namespace
kubectl apply -f k8s/namespace.yaml

# 2. Storage (PVCs for checkpoints + HF model cache)
kubectl apply -f k8s/pvc.yaml

# 3. Hyperparameter config
kubectl apply -f k8s/configmap.yaml

# 4. Secrets — create imperatively so real tokens are never in git
kubectl create secret generic rl-secrets -n rl-training \
  --from-literal=HF_TOKEN=hf_your_token_here

# 5. (Optional) Async rollout engine on a separate GPU pool
kubectl apply -f k8s/rollout-service.yaml

# 6. Launch the training job
kubectl apply -f k8s/trainer-job.yaml
```

---

## Step 4 — Monitor Training

### Watch job status

```bash
kubectl get pytorchjob rl-trainer -n rl-training -w
```

### Tail master logs (where step metrics are printed)

```bash
kubectl logs -n rl-training \
  -l job-name=rl-trainer,replica-type=master \
  -f --tail=100
```

### Tail worker logs

```bash
kubectl logs -n rl-training \
  -l job-name=rl-trainer,replica-type=worker \
  -f --tail=100
```

### GPU utilisation on a pod

```bash
# Get pod name first
kubectl get pods -n rl-training

kubectl exec -n rl-training <pod-name> -- nvidia-smi dmon -s u
```

### Check NCCL connectivity (run from inside a trainer pod)

```bash
kubectl exec -it -n rl-training <master-pod-name> -- bash
# Inside the pod:
NCCL_DEBUG=INFO torchrun --nproc_per_node=8 -m torch.distributed.run \
  --nnodes=1 --node_rank=0 --master_addr=localhost --master_port=23456 \
  -c "import torch.distributed as d; d.init_process_group('nccl'); print('NCCL OK')"
```

---

## Step 5 — Delete / Restart Job

```bash
# Delete job (pods are cleaned up automatically)
kubectl delete pytorchjob rl-trainer -n rl-training

# Re-apply after editing trainer-job.yaml
kubectl apply -f k8s/trainer-job.yaml
```

---

## Step 6 — Retrieve Checkpoints

Checkpoints are written to the shared PVC at `$CHECKPOINT_DIR` (default `/checkpoints/rl`).
Attach a utility pod to read them without needing a running trainer:

```bash
kubectl run -it --rm checkpoint-reader \
  --image=python:3.11-slim \
  --namespace=rl-training \
  --overrides='{
    "spec": {
      "volumes": [{"name":"ckpt","persistentVolumeClaim":{"claimName":"rl-checkpoints"}}],
      "containers": [{
        "name": "checkpoint-reader",
        "image": "python:3.11-slim",
        "command": ["bash"],
        "volumeMounts": [{"name":"ckpt","mountPath":"/checkpoints"}]
      }]
    }
  }' -- bash

# Inside the pod
ls /checkpoints/rl/
```

---

## Configuration Reference

All hyperparameters are controlled via `k8s/configmap.yaml`. Key fields:


| Key               | Default                          | Description                                 |
| ----------------- | -------------------------------- | ------------------------------------------- |
| `MODEL_NAME`      | `meta-llama/Llama-3-8B-Instruct` | HuggingFace model ID                        |
| `ALGO`            | `grpo`                           | `grpo` or `ppo`                             |
| `NUM_STEPS`       | `1000`                           | Total training steps                        |
| `GROUP_SIZE`      | `8`                              | G samples per prompt (GRPO group size)      |
| `BATCH_SIZE`      | `16`                             | Prompts per step                            |
| `MAX_NEW_TOKENS`  | `512`                            | Max tokens generated per response           |
| `LR`              | `1e-6`                           | AdamW learning rate                         |
| `KL_COEF`         | `0.01`                           | KL penalty coefficient vs reference model   |
| `CLIP_EPS`        | `0.2`                            | PPO clip ratio ε                            |
| `SYNC_EVERY`      | `1`                              | Sync actor weights to rollout every N steps |
| `SAVE_EVERY`      | `100`                            | Save checkpoint every N steps               |
| `TP_SIZE`         | `4`                              | vLLM tensor-parallel size                   |
| `REWARD_MODE`     | `verifiable`                     | `verifiable`, `neural`, or `hybrid`         |
| `CHECKPOINT_DIR`  | `/checkpoints/rl`                | PVC-mounted checkpoint path                 |
| `NCCL_IB_DISABLE` | `0`                              | Set `1` if InfiniBand is not available      |


To update a value without redeploying the job:

```bash
kubectl edit configmap rl-config -n rl-training
# Then restart the job:
kubectl delete pytorchjob rl-trainer -n rl-training
kubectl apply  -f k8s/trainer-job.yaml
```

---

## Cluster Adaptation


| Scenario                    | Change                                                                    |
| --------------------------- | ------------------------------------------------------------------------- |
| **No InfiniBand**           | `NCCL_IB_DISABLE: "1"` in configmap                                       |
| **AWS EKS + EFS**           | `storageClassName: efs-sc` in pvc.yaml (default)                          |
| **GKE + Filestore**         | `storageClassName: standard-rwx` in pvc.yaml                              |
| **Azure AKS + Azure Files** | `storageClassName: azurefile-csi` in pvc.yaml                             |
| **Single node (dev)**       | `nnodes=1`, remove `Worker` block from trainer-job.yaml                   |
| **GRPO → PPO**              | `ALGO: ppo` in configmap; critic uses additional GPU memory               |
| **Async rollout**           | Keep rollout-service.yaml; point train.py to `http://rollout-engine:8000` |
| **Larger model (70B+)**     | Increase `TP_SIZE` to 8; add more Worker replicas; set ZeRO stage 3       |


---

## Algorithm Comparison


|                  | GRPO                                              | PPO                              |
| ---------------- | ------------------------------------------------- | -------------------------------- |
| **Critic model** | None                                              | Required (same size as actor)    |
| **Advantage**    | Group-relative: `(r - mean) / std` over G samples | GAE using critic value estimates |
| **GPU memory**   | Lower (no critic)                                 | ~2× actor memory                 |
| **Best for**     | Verifiable rewards (math, code)                   | Dense reward signals             |
| **Stability**    | High (no value function bias)                     | Requires careful critic warm-up  |


---

## Troubleshooting

### NCCL timeout / hang at init

```bash
# Check pods can reach each other
kubectl exec -n rl-training <master-pod> -- ping <worker-pod-ip>

# Ensure NCCL_SOCKET_IFNAME matches the pod network interface
kubectl exec -n rl-training <pod> -- ip addr show
# Then set NCCL_SOCKET_IFNAME to the correct interface (e.g. eth0, ens3)
```

### OOM on trainer pod

- Reduce `BATCH_SIZE` or `MAX_NEW_TOKENS` in configmap
- Enable activation checkpointing: add `--gradient_checkpointing` to train.py args
- Switch from PPO to GRPO (eliminates critic GPU memory)

### vLLM rollout engine not starting

```bash
kubectl logs -n rl-training deployment/rollout-engine
# Common cause: TP_SIZE > available GPUs on the rollout pod
# Fix: reduce TP_SIZE or increase GPU limit in rollout-service.yaml
```

### Checkpoint not found on resume

```bash
# Verify PVC is bound
kubectl get pvc -n rl-training

# Check files are written
kubectl exec -n rl-training <trainer-pod> -- ls /checkpoints/rl/
```

