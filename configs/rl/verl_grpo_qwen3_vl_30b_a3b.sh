#!/usr/bin/env bash
# Stage 3 Ablation Baseline: Vanilla GRPO on Qwen3-VL-30B-A3B
# Contrast against `verl_dapo_qwen3_vl_30b_a3b.sh`:
#   - Symmetric clip (0.20 / 0.20) instead of DAPO Clip-Higher (0.20 / 0.28)
#   - KL penalty enabled (use_kl_loss=True, kl_loss_coef=0.001)
#   - seq-mean-token-mean loss aggregation instead of token-mean

set -euo pipefail

MODEL_PATH=${MODEL_PATH:-"checkpoints/qwen3_vl_30b_a3b_sft"}
TRAIN_PARQUET=${TRAIN_PARQUET:-"data/processed/rl_train.parquet"}
VAL_PARQUET=${VAL_PARQUET:-"data/processed/rl_test.parquet"}
REWARD_PATH=${REWARD_PATH:-"env/listwise_reward.py"}
NNODES=${NNODES:-1}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="${TRAIN_PARQUET}" \
  data.val_files="${VAL_PARQUET}" \
  data.train_batch_size=128 \
  data.max_prompt_length=6144 \
  data.max_response_length=2048 \
  data.filter_overlong_prompts=True \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.actor.strategy=megatron \
  actor_rollout_ref.actor.megatron.tensor_model_parallel_size=2 \
  actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1 \
  actor_rollout_ref.actor.megatron.expert_model_parallel_size=8 \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 \
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
  actor_rollout_ref.actor.clip_ratio_low=0.20 \
  actor_rollout_ref.actor.clip_ratio_high=0.20 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.75 \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  custom_reward_function.path="${REWARD_PATH}" \
  custom_reward_function.name=compute_score \
  trainer.project_name=mm_rec_agent_moe \
  trainer.experiment_name=qwen3_vl_30b_a3b_grpo_baseline \
  trainer.n_gpus_per_node="${GPUS_PER_NODE}" \
  trainer.nnodes="${NNODES}" \
  trainer.save_freq=50 \
  trainer.test_freq=25 \
  trainer.total_epochs=3
