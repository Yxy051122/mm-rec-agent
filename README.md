# MM-Rec-Agent (Qwen3-VL MoE Edition)

**End-to-End Multimodal Domain CPT, Cross-Modal Retrieval, Multi-Turn Agentic List-wise RL & Serving Distillation for Search & Recommendation**

> **Backbone Track (Option B — Frontier MoE Scaling)**
> - **Fast Ablation & Online Serving Target**: `Qwen3-VL-30B-A3B` (MoE, 3B active) / `Qwen3-VL-8B` (Dense)
> - **Flagship Offline Teacher & Scaling Track**: `Qwen3-VL-235B-A22B` (MoE, 22B active)
> - **Compute Fabric**: Multi-node `8×H100` + `GB200 NVL` clusters (TP / PP / EP / FP8)

---

## 1. Architecture Overview

```text
Stage 1: Domain CPT (Interleaved Multi-Image + Video Frames + OCR + Attrs + Query, 6 : 2.5 : 1.5 mix)
   │  Qwen3-VL-30B-A3B (ablation) ──► Qwen3-VL-235B-A22B (Megatron-Core TP/PP/EP + FP8)
   ▼
Stage 2: Cross-Modal Retrieval Alignment + Multi-Turn Tool Cold-Start SFT
   │  Hard Negatives (ESCI Substitute/Complement) + Rejection-Sampled <think>/<tool_call>/<rank>
   ▼
Stage 3: Large-Scale Agentic List-wise RL (verl + SGLang/vLLM, GRPO vs DAPO)
   │  In-memory Tools: zoom_in(item_id) / get_reviews(item_id, aspect) / get_attrs(item_id)
   │  Verifiable Reward: α·NDCG@K + β·ConstraintMatch - γ·ToolCost + δ·Format
   ▼
Stage 4: Industrial Serving Closure (235B-A22B Teacher ──► 30B-A3B / 8B Student Distillation)
      FP8 / AWQ Serving Benchmark ──► NDCG@10 vs. P99 Latency (ms) Pareto Frontier
```

---

## 2. Why Frontier MoE (`30B-A3B` & `235B-A22B`)?

1. **Compute-Efficiency in Multi-Turn Rollouts**: `235B-A22B` has flagship 235B knowledge capacity (critical for fine-grained visual attributes, multi-product tradeoffs, and multi-step tool correction) while activating only 22B parameters per token—making long-context multi-image rollout generation dramatically faster than comparable massive dense models on GB200 NVLink domains.
2. **Real-World Post-Training System Challenges (Core Learnings)**:
   - **Expert Parallelism (EP) & All-to-All Overlap**: Comparing H100 InfiniBand vs. GB200 NVLink domain for EP=8/16/32 token dispatch/combine.
   - **MoE Router Stability in CPT & RL**: Balancing `router_aux_loss` / bias-based load balancing vs. expert specialization across visual vs. text tokens.
   - **Training–Inference Mismatch in MoE RL**: Mitigating router-selection drift between SGLang/vLLM rollout engines and Megatron-Core training forward passes (importance sampling clipping / routing replay / FP8 calibration).
   - **Dynamic Visual Token Budgeting**: Initial pass on 224px thumbnails + selective `zoom_in` to 672px/1024px only on ambiguous candidates.

---

## 3. Milestone & Experiment Tracking (Live Push Board)

| Tag | Stage | Status | Key Deliverable |
| :--- | :--- | :---: | :--- |
| `v0.1-baselines` | Data + Eval + Sandbox + Baselines | 🟡 In Progress | ESCI + Reviews 2023 + Interleaved CPT builder, SigLIP / BGE / Qwen3-VL zero-shot table |
| `v0.2-moe-cpt` | Stage 1 Domain CPT (`30B-A3B` → `235B-A22B`) | ⬜ Planned | Data ratio ablation (`40/60/80%`), Interleaved vs Pair, `MMBench`/`OCRBench` retention, MFU/EP profiling |
| `v0.3-retrieval-sft` | Stage 2 Retrieval + Cold-Start SFT | ⬜ Planned | `Recall@1/5/10` vs CLIP/SigLIP/BGE-M3 + filtered multi-turn tool SFT |
| `v0.4-30b-rl-ablation` | Stage 3 `30B-A3B` Agentic RL Ablations | ⬜ Planned | SFT vs GRPO vs DAPO (Entropy/Length/Grad%), Point-wise vs List-wise, Static Hi-Res vs `zoom_in` |
| `v0.5-235b-rl` | Stage 3 `235B-A22B` Flagship RL | ⬜ Planned | Difficulty-bucketed Scaling (`30B-A3B` vs `235B-A22B`), MoE RL stability telemetry, Case Studies |
| `v1.0-release` | Stage 4 Distillation + Latency Pareto | ⬜ Planned | `235B-A22B → 30B-A3B / 8B` distillation + FP8/AWQ P99 latency vs NDCG Pareto curve |

### Main Benchmark Table (Update on Every Push)

| Model | Stage | NDCG@5 | NDCG@10 | MRR | Hard-Split NDCG@10 | Constraint Pass% | Avg Tools | OCRBench | MMBench | P99 Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BGE-Reranker-v2-M3 (Text) | Baseline | - | - | - | - | - | 0 | N/A | N/A | - |
| SigLIP-SO400M (Dual-Enc) | Baseline | - | - | - | - | - | 0 | N/A | N/A | - |
| Qwen3-VL-30B-A3B | Zero-shot | - | - | - | - | - | 0 | - | - | - |
| Qwen3-VL-235B-A22B | Zero-shot | - | - | - | - | - | 0 | - | - | - |
| Qwen3-VL-30B-A3B | + CPT | - | - | - | - | - | 0 | - | - | - |
| Qwen3-VL-235B-A22B | + CPT | - | - | - | - | - | 0 | - | - | - |
| Qwen3-VL-30B-A3B | + CPT + DAPO | - | - | - | - | - | - | - | - | - |
| Qwen3-VL-235B-A22B | + CPT + DAPO | - | - | - | - | - | - | - | - | - |
| Qwen3-VL-8B / 30B-A3B | Distilled (FP8) | - | - | - | - | - | - | - | - | - |

---

## 4. Repository Structure

```text
mm-rec-agent/
├── configs/
│   ├── cpt/          # Megatron-Core MoE CPT configs (30B-A3B & 235B-A22B, H100 & GB200)
│   ├── rl/           # verl + SGLang/vLLM DAPO/GRPO scripts for Qwen3-VL MoE
│   ├── sft/          # Cold-start SFT configs
│   └── distill/      # 235B -> 30B-A3B / 8B distillation & serving bench configs
├── data_pipeline/    # ESCI + Reviews 2023 + Interleaved CPT & difficulty bucket builder
├── env/              # In-memory sub-5ms tool sandbox & verl-compatible listwise NDCG reward
├── eval/             # Unified reranking, retrieval, general retention & latency evaluators
├── training/         # CPT, retrieval alignment, RL workers & distillation scripts
└── scripts/          # Local smoke tests & cluster launch helpers
```

---

## 5. Quickstart (Local Smoke Test → Cluster Push)

```bash
# 1. Verify sandbox, reward, data builder & evaluator locally (zero GPU required)
python3 scripts/smoke_test.py

# 2. Build real ESCI + Amazon 2023 benchmark & interleaved CPT shards on cluster
python3 data_pipeline/build_esci_benchmark.py \
  --esci_path /data/esci/shopping_queries_dataset_examples.parquet \
  --meta_path /data/amazon2023/meta_merged.jsonl \
  --output_dir /data/mm_rec_agent \
  --max_train_queries 20000 --max_test_queries 2000

# 3. Launch Stage 3 RL (fast ablation on 30B-A3B first, then 235B-A22B)
bash configs/rl/verl_dapo_qwen3_vl_30b_a3b.sh
```

---

## 6. Apple Bolt Cluster Operations (`apple-bolt` 4.x)

Always strip local HTTP/SOCKS proxies for `*.apple.com` endpoints (`NO_PROXY=".apple.com,apple.com"`):

```bash
# 0. Inspect live free H100 / H200 / B200 / GB200 pools & your project quotas
python3 ~/.codex/skills/apple-bolt/scripts/bolt_helper.py pools
python3 ~/.codex/skills/apple-bolt/scripts/bolt_helper.py quotas

# 1. Pure-CPU data prep & multi-res image packing (avoids 24h Low-GPU-Util Reaper)
bolt task submit --config configs/bolt/01_data_prep_cpu.yaml --tar . --max-retries 3

# 2. v0.1 Baselines on 8x H200/H100/B200 (chains Step 1 artifacts over datacenter fabric)
DATA_TASK_ID=<step1_id> bolt task submit --config configs/bolt/02_baselines_8gpu.yaml --tar . --max-retries 3

# 3. Stage 1 Domain CPT (235B-A22B on gcp_8 GB200 NVLink rack: 4gpu x 16 nodes = 64 GPUs)
bolt batch submit --config configs/bolt/03_cpt_235b_batch_gb200.yaml --tar .

# 4. Stage 3 Agentic RL (verl + SGLang DAPO on KubeRay — auto-tears down on exit)
bolt rayjob submit --config configs/bolt/04_rl_verl_rayjob_30b.yaml --tar .
bolt rayjob submit --config configs/bolt/05_rl_verl_rayjob_235b.yaml --tar .
```

---

## 7. Zero-Touch Autonomous Execution (`scripts/run_autopilot.py`)

All Bolt configs in `configs/bolt/` are tuned to your live `apple_spot` capacity pools:
- **CPU Prep**: `16cpu` on `kube_v2_us_central_2a` / `gcp_8` / `aws_6`
- **8-GPU Fast Runs (Baselines, 30B CPT, Stage 2, 30B RL, Distill)**: `kube_v2_us_central_2a` (`8x H200-141GB`, 729 free GPUs, 30TB NVMe) with `aws_10` (`B200`) & `gcp_5` (`H100`) fallbacks
- **64-GPU Flagship MoE Runs (235B-A22B CPT & DAPO RL)**: `kube_v2_us_central_2a` (`8gpu x 8 = 64 H200`, inside 80-GPU `apple_spot` cap) or `gcp_8` (`4gpu x 16 = 64 GB200` NVLink rack)

Launch the entire 6-stage pipeline once in background (auto-submits, polls, retries, pulls JSON metrics, renders SVG charts, updates README, tags & pushes `v0.1-baselines` → `v1.0-release`):

```bash
nohup /Users/xiaoyayi/dev/bolt-cli/venv-new/bin/python3 scripts/run_autopilot.py > autopilot.log 2>&1 &
tail -f autopilot.log
```
