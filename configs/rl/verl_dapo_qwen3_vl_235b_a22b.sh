#!/usr/bin/env bash
# Stage 3 Agentic List-wise RL (DAPO) — Flagship Track: Qwen3-VL-235B-A22B
# Target: 8~16 nodes x 8xH100 OR GB200 NVL72.
#
# Key MoE RL Stability Controls:
#   1. DAPO Clip-Higher (0.20 / 0.28) + Token-mean loss + Zero/low KL to sustain exploration
#   2. Importance-sampling / rollout-train mismatch monitoring (critical for MoE router drift
#      between SGLang/vLLM inference engine and Megatron-Core training forward pass)
#   3. High-throughput SGLang rollout with Prefix Caching to reuse multi-image prompt KV across n=8~16 samples.

set -euo pipefail

MODEL_PATH=${MODEL_PATH:-"checkpoints/qwen3_vl_235b_a22b_sft"}
TRAIN_PARQUET=${TRAIN_PARQUET:-"data/processed/rl_train.parquet"}
VAL_PARQUET=${VAL_PARQUET:-"data/processed/rl_test.parquet"}
REWARD_PATH=${REWARD_PATH:-"env/listwise_reward.py"}
NNODES=${NNODES:-8}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="${TRAIN_PARQUET}" \
  data.val_files="${VAL_PARQUET}" \
  data.train_batch_size=256 \
  data.max_prompt_length=8192 \
  data.max_response_length=2048 \
  data.filter_overlong_prompts=True \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.actor.strategy=megatron \
  actor_rollout_ref.actor.megatron.tensor_model_parallel_size=4 \
  actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=2 \
  actor_rollout_ref.actor.megatron.expert_model_parallel_size=8 \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.clip_ratio_low=0.20 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.70 \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  custom_reward_function.path="${REWARD_PATH}" \
  custom_reward_function.name=compute_score \
  trainer.project_name=mm_rec_agent_moe \
  trainer.experiment_name=qwen3_vl_235b_a22b_dapo \
  trainer.n_gpus_per_node="${GPUS_PER_NODE}" \
  trainer.nnodes="${NNODES}" \
  trainer.save_freq=25 \
  trainer.test_freq=25 \
  trainer.total_epochs=2
