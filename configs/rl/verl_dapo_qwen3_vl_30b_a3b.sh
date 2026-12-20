#!/usr/bin/env bash
# Stage 3 Agentic List-wise RL (DAPO) — Fast Ablation Track: Qwen3-VL-30B-A3B
# Runs on 1~2 nodes x 8xH100 (or 1x GB200 node) with verl + Megatron-Core + SGLang/vLLM.

set -euo pipefail

MODEL_PATH=${MODEL_PATH:-"checkpoints/qwen3_vl_30b_a3b_sft"}
TRAIN_PARQUET=${TRAIN_PARQUET:-"data/processed/rl_train.parquet"}
VAL_PARQUET=${VAL_PARQUET:-"data/processed/rl_test.parquet"}
REWARD_PATH=${REWARD_PATH:-"env/listwise_reward.py"}
NNODES=${NNODES:-2}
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
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.clip_ratio_low=0.20 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.use_kl_loss=False \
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
  trainer.experiment_name=qwen3_vl_30b_a3b_dapo \
  trainer.n_gpus_per_node="${GPUS_PER_NODE}" \
  trainer.nnodes="${NNODES}" \
  trainer.save_freq=50 \
  trainer.test_freq=25 \
  trainer.total_epochs=3
