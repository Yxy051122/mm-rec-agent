# MM-Rec-Agent

Multimodal e-commerce ranking with Qwen3-VL MoE models: domain continued pre-training (CPT), retrieval alignment,
cold-start SFT, and reinforcement learning with a list-wise ranking reward.

- **Models**: `Qwen3-VL-30B-A3B` (MoE, 3B active) for fast runs and ablations; `Qwen3-VL-235B-A22B` (MoE, 22B active) as the large model and distillation teacher.
- **Data**: [`Marqo/marqo-GS-10M`](https://huggingface.co/datasets/Marqo/marqo-GS-10M) product search pairs with product images.
- **Training stack**: PyTorch FSDP2, Hugging Face Transformers, [verl](https://github.com/volcengine/verl) + vLLM for RL.

## Pipeline

```text
01 data prep     Marqo-GS-10M -> per-query episodes (5-10 candidates, 224px + 672px images) + interleaved CPT docs
02 baselines     lexical overlap, SigLIP, BGE-reranker, Qwen3-VL zero-shot with tools
03 domain CPT    FSDP2 multimodal CPT on 30B-A3B (8 GPUs) and 235B-A22B (64 GPUs, multi-node)
04 align + SFT   SigLIP InfoNCE retrieval alignment; cold-start SFT on tool-use trajectories
05 RL            verl GRPO vs DAPO on 30B-A3B; DAPO on 235B-A22B
06 distill       235B teacher -> 30B student, FP8 latency benchmark
```

Each stage is a shell script in `scripts/stages/` that reads from `$ARTIFACT_DIR` and writes back to it, so stages can
run on different machines as long as they share that directory.

### Reward

`env/listwise_reward.py` scores a `<rank>[...]</rank>` answer against graded labels (Exact 3, Substitute 2,
Complement 1, Irrelevant 0):

```text
R = 0.70 * NDCG@10 + 0.20 * ConstraintMatch(top 3) + 0.10 * Format - ToolCost
```

`ConstraintMatch` checks price limits, required attributes and excluded brands parsed from the query. `ToolCost` is
free for the first two tool calls and grows after that. The reward is plugged into verl via
`reward.custom_reward_function`.

### Tools

`env/search_sandbox.py` keeps all candidates in memory and serves `zoom_in` (672px image), `get_reviews`, `get_attrs`
and `filter_by_attr`. Starting from thumbnails and zooming only when needed cuts visual tokens by about 75% against
sending every image at high resolution (measured on the smoke-test episodes).

## Status

| Stage | Status |
| :--- | :--- |
| 01 data prep | done: 16,006 train / 1,608 test queries, 134,822 interleaved CPT documents, 0 missing or corrupt images in a 50-image sample |
| 02 baselines | run, but **invalid**: see the known issue below |
| 03 CPT 30B-A3B | done: 500 steps on 8 × H100, final loss 0.680, peak memory 36.4 GB per GPU |
| 03 CPT 235B-A22B | done: 500 steps on 64 × H100, final loss 0.682, peak memory 54.4 GB per GPU |
| 04 alignment + SFT | done: SigLIP 2 epochs on 32,011 triplets (InfoNCE 0.738 → 0.676); 30B SFT 2 epochs on 4,000 trajectories |
| 05 RL | GRPO and DAPO runs on 30B-A3B and DAPO on 235B-A22B were started on the data from stage 01; results are not reported here because of the issue below |
| 06 distillation | not run |

Retention on general benchmarks (OCRBench / MMBench / MMStar via `eval/eval_general.py`) has not been measured yet.

## Known issues

**Candidate order leaked the labels in the first data build.** Marqo-GS-10M lists the products for each query
best-first, and stage 01 kept that order in the prompt. Graded labels were then assigned by rank, so the first
candidate was always an Exact match. A model could score well by repeating the input order:

- Qwen3-VL-30B-A3B zero-shot put the first listed candidate on top in 55 of 62 checked test queries, and copied the
  whole input order in 31 of them.
- The embedding baselines (SigLIP, BGE), which do not see the order, kept the first candidate on top in only 9 of 65.

Because of this, the stage 02 baseline numbers and the stage 05 RL scores from that build do not measure ranking
ability, so they are not reported. The SFT loss is also not meaningful: the trajectories were written by a script
from the labels in the same order, and the loss fell to almost zero.

The fix shuffles candidates per query in `build_episode` (deterministic, seeded by the query). `scripts/smoke_test.py`
checks that episodes built from best-first input are no longer in label order. It fails without the shuffle and passes
with it. Stages 01–05 have to be rerun on the new data before any ranking numbers are reported.

**Other limitations**

- Labels come from Marqo's relevance scores split by rank within each query (top 20% Exact, then Substitute,
  Complement, Irrelevant), not from human ESCI labels.
- The verl scripts train on single-turn ranking. The multi-turn tool loop in `training/rl/multi_turn_agent_loop.py`
  is tested on its own but is not yet connected to verl, so the RL policy does not call tools during training.
- `parallelism` and FP8 settings in `configs/cpt/*.yaml` apply to the optional Megatron-Core backend only. The FSDP2
  backend that produced the numbers above trains in BF16.

## Repository layout

```text
configs/        CPT, SFT, RL (verl) and distillation configs
data_pipeline/  dataset download, image packing, episode builder, CPT mixer, validation
env/            in-memory tool sandbox and list-wise reward
eval/           ranking, retrieval, latency and general-retention evaluators
training/       CPT (FSDP2), retrieval alignment, SFT, multi-turn rollout, distillation
scripts/        stage scripts, environment setup, multi-node launcher, smoke test
```

## Running

Local check, no GPU needed (needs `numpy pandas pyarrow pillow pyyaml`):

```bash
python3 scripts/smoke_test.py
```

On a GPU machine:

```bash
bash scripts/setup_rl_env.sh                 # or setup_gpu_env.sh when RL is not needed
export ARTIFACT_DIR=/shared/mm-rec CHECKPOINT_DIR=/local/ckpt
bash scripts/stages/01_data_prep.sh
bash scripts/stages/03a_cpt_30b.sh
bash scripts/stages/04_retrieval_sft.sh
bash scripts/stages/05a_rl_30b.sh            # GRPO, then DAPO
```

Multi-node stages (`03b_cpt_235b.sh`, `05b_rl_235b.sh`) run once per node with `NNODES`, `NODE_RANK`, `MASTER_ADDR`
and `GPUS_PER_NODE` set. The RL stage starts a Ray cluster through `scripts/launch_verl_multinode.sh`.

Set `PIPELINE_PROFILE=smoke` for a few-step run of any stage, and `METRICS_LOG=<file>.jsonl` to save training metrics.
