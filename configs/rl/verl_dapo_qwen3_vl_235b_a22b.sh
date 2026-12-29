#!/usr/bin/env bash
# Stage 3 List-wise RL (qwen3_vl_235b_a22b_dapo)
# Auto-selects `megatron` vs `fsdp2` and `sglang` vs `vllm` based on installed container stack,
# wires checkpoint auto-resume (`CHECKPOINT_DIR`), and supports `PIPELINE_PROFILE=smoke|full`.

set -euo pipefail

PROFILE="${PIPELINE_PROFILE:-full}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-235B-A22B-Instruct}"
TRAIN_PARQUET="${TRAIN_PARQUET:-/mnt/data/rl_train.parquet}"
VAL_PARQUET="${VAL_PARQUET:-/mnt/data/rl_test.parquet}"
REWARD_PATH="${REWARD_PATH:-${PWD}/env/listwise_reward.py}"
NNODES="${NNODES:-8}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
CKPT_DIR="${CHECKPOINT_DIR:-/mnt/checkpoints}/verl_qwen3_vl_235b_a22b_dapo"
mkdir -p "${CKPT_DIR}"

# Auto-detect Actor Strategy (`megatron` only when Megatron-Core + TransformerEngine exist; else `fsdp2`)
ACTOR_STRATEGY="${VERL_ACTOR_STRATEGY:-auto}"
if [[ "${ACTOR_STRATEGY}" == "auto" ]]; then
  if python3 -c "import megatron.core, transformer_engine" 2>/dev/null; then
    ACTOR_STRATEGY="megatron"
  else
    ACTOR_STRATEGY="fsdp2"
  fi
fi

# Auto-detect Rollout Engine (`sglang` only when nvcc exists AND sglang is importable; else `vllm`)
ROLLOUT_NAME="${VERL_ROLLOUT_NAME:-auto}"
if [[ "${ROLLOUT_NAME}" == "auto" ]]; then
  if (command -v nvcc >/dev/null 2>&1 || [[ -x /usr/local/cuda/bin/nvcc ]]) && python3 -c "import sglang" 2>/dev/null; then
    ROLLOUT_NAME="sglang"
  else
    ROLLOUT_NAME="vllm"
  fi
fi

if [[ "${PROFILE}" == "smoke" ]]; then
  TRAIN_BS=32
  MINI_BS=16
  ROLLOUT_N=4
  MAX_RESP=512
  SAVE_FREQ=2
  TEST_FREQ=2
  MAX_ACTOR_CKPT=1
  TOTAL_EPOCHS=1
  EXTRA_TRAINER_ARGS=(trainer.total_training_steps=3)
else
  TRAIN_BS=256
  MINI_BS=64
  ROLLOUT_N=8
  MAX_RESP=2048
  SAVE_FREQ=15
  TEST_FREQ=15
  MAX_ACTOR_CKPT=1
  TOTAL_EPOCHS=2
  EXTRA_TRAINER_ARGS=()
fi

# Auto-adapt memory settings for 80GB H100 vs 141GB+ H200/B200 nodes
GPU_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9' || true)"
GPU_VRAM_MIB="${GPU_VRAM_MIB:-140000}"
if [[ "${GPU_VRAM_MIB}" -lt 100000 ]]; then
  # On 80GB H100 nodes with ample host RAM, offload BF16 params+opt (~176GB/node)
  # to leave maximum VRAM for 235B TP=8 vLLM rollout KV cache, and cap dynamic micro-batch tokens
  # to 6144 (4096 prompt + 2048 response; dataset max prompt is 1548) + chunked/checkpointed entropy
  # so padded SDPA MoE backward stays ~45GB / 79.2GB instead of OOMing at 75.3GB.
  FSDP_PARAM_OFFLOAD=True
  FSDP_OPT_OFFLOAD=True
  ROLLOUT_GPU_MEM=0.85
  ROLLOUT_ENFORCE_EAGER=True
  MAX_PROMPT_LEN=4096
  ROLLOUT_MAX_MODEL_LEN=8192
  ROLLOUT_MAX_NUM_SEQS=64
  PPO_MAX_TOKEN_LEN=6144
  LOG_PROB_MAX_TOKEN_LEN=8192
  ENTROPY_CHUNKING=True
else
  FSDP_PARAM_OFFLOAD=False
  FSDP_OPT_OFFLOAD=False
  ROLLOUT_GPU_MEM=0.70
  ROLLOUT_ENFORCE_EAGER=False
  MAX_PROMPT_LEN=8192
  ROLLOUT_MAX_MODEL_LEN=16384
  ROLLOUT_MAX_NUM_SEQS=128
  PPO_MAX_TOKEN_LEN=16384
  LOG_PROB_MAX_TOKEN_LEN=16384
  ENTROPY_CHUNKING=False
fi

# Only enable wandb logger when WANDB_API_KEY is configured (prevents unattended crash)
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  TRAINER_LOGGER='["console","wandb"]'
else
  TRAINER_LOGGER='["console"]'
fi

# Auto-select attention backend (`flash_attention_2` when flash_attn is installed; else PyTorch native `sdpa`)
if python3 -c "import flash_attn" 2>/dev/null; then
  ATTN_IMPL="flash_attention_2"
  USE_REMOVE_PADDING="True"
else
  ATTN_IMPL="sdpa"
  USE_REMOVE_PADDING="False"
fi

STRATEGY_ARGS=()
if [[ "${ACTOR_STRATEGY}" == "megatron" ]]; then
  STRATEGY_ARGS+=(
    actor_rollout_ref.actor.strategy=megatron
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=4
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=2
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=8
  )
else
  STRATEGY_ARGS+=(
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
    "actor_rollout_ref.actor.fsdp_config.param_offload=${FSDP_PARAM_OFFLOAD}"
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=${FSDP_OPT_OFFLOAD}"
    "actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=${ENTROPY_CHUNKING}"
    "actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=${ENTROPY_CHUNKING}"
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
    actor_rollout_ref.ref.fsdp_config.param_offload=True
  )
fi

echo "[verl] exp=qwen3_vl_235b_a22b_dapo profile=${PROFILE} strategy=${ACTOR_STRATEGY} rollout=${ROLLOUT_NAME} attn=${ATTN_IMPL} rmpad=${USE_REMOVE_PADDING} vram_mib=${GPU_VRAM_MIB} param_offload=${FSDP_PARAM_OFFLOAD} opt_offload=${FSDP_OPT_OFFLOAD} ppo_max_tok=${PPO_MAX_TOKEN_LEN} entropy_chunk=${ENTROPY_CHUNKING} nnodes=${NNODES}x${GPUS_PER_NODE} ckpt=${CKPT_DIR}"

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="${TRAIN_PARQUET}" \
  data.val_files="${VAL_PARQUET}" \
  data.train_batch_size="${TRAIN_BS}" \
  data.max_prompt_length="${MAX_PROMPT_LEN}" \
  data.max_response_length="${MAX_RESP}" \
  data.filter_overlong_prompts=True \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  +actor_rollout_ref.model.override_config.attn_implementation="${ATTN_IMPL}" \
  actor_rollout_ref.model.use_remove_padding="${USE_REMOVE_PADDING}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  "${STRATEGY_ARGS[@]}" \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BS}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN}" \
  actor_rollout_ref.actor.entropy_from_logits_with_chunking="${ENTROPY_CHUNKING}" \
  actor_rollout_ref.actor.entropy_checkpointing="${ENTROPY_CHUNKING}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN}" \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.clip_ratio_low=0.20 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.rollout.name="${ROLLOUT_NAME}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
  actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM}" \
  actor_rollout_ref.rollout.enforce_eager="${ROLLOUT_ENFORCE_EAGER}" \
  actor_rollout_ref.rollout.max_model_len="${ROLLOUT_MAX_MODEL_LEN}" \
  actor_rollout_ref.rollout.max_num_batched_tokens="${ROLLOUT_MAX_MODEL_LEN}" \
  actor_rollout_ref.rollout.max_num_seqs="${ROLLOUT_MAX_NUM_SEQS}" \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN}" \
  reward.custom_reward_function.path="${REWARD_PATH}" \
  reward.custom_reward_function.name=compute_score \
  trainer.logger="${TRAINER_LOGGER}" \
  trainer.project_name=mm_rec_agent_moe \
  trainer.experiment_name=qwen3_vl_235b_a22b_dapo \
  trainer.default_local_dir="${CKPT_DIR}" \
  trainer.resume_mode=auto \
  trainer.n_gpus_per_node="${GPUS_PER_NODE}" \
  trainer.nnodes="${NNODES}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.max_actor_ckpt_to_keep="${MAX_ACTOR_CKPT}" \
  trainer.test_freq="${TEST_FREQ}" \
  trainer.total_epochs="${TOTAL_EPOCHS}" \
  "${EXTRA_TRAINER_ARGS[@]}"
