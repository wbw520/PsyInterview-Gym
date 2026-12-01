#!/bin/bash
# Multi-turn GRPO of the interviewer policy. Runs INSIDE the verl container on one held node (8 cards):
#   RUN=grpo_s1 TRAIN_GPUS=0,1,2,3,4,5,6,7 bash train/run_in_container.sh train/grpo_e006.sh [hydra overrides...]
# The trainer node holds the actor (FSDP2, LoRA) and the vLLM rollout engines (hybrid, one per card); the patients are the
# simulator services of the four training families on the other nodes.
# Start: the SFT cold-start policy. Episode, reward and masks: gym/policy/agent_loop.py.
set -euo pipefail
R=${IG_ROOT:?set IG_ROOT}
C=$(cd "$(dirname "$0")/.." && pwd)
O=$R/outputs/interview-gym
D=${DATA:-$O/grpo_e006}
RUN=${RUN:-grpo_s1}
MODEL=${MODEL:-$O/sft_e005/runs/truth_lora/merged}
NGPU=$(echo "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -c .)
unset ROCR_VISIBLE_DEVICES ZE_AFFINITY_MASK HIP_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false HOME=/tmp/dp-home-$USER
# Ray keeps its session files under TMPDIR, which is on the shared file system.
# the shared file system is 99% full in percent although tens of TB are free, and Ray refuses to create objects above 95%: raise that line.
export RAY_local_fs_capacity_threshold=0.9995
# A rollout engine sometimes HANGS (seen 3 times in about 240 steps, always on cards 0-3 of node 0, no ECC / remap errors):
# 'running: 29, finished: 3' for the whole timeout, then 'RPC call to sample_tokens timed out' and the run dies. A longer
# timeout only delays the death by half an hour; the supervisor's restart is the remedy, so the
# hang is detected early.
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-300}
# pyhook: CPU weight init on every FSDP rank (sitecustomize.py); code: gym.policy.agent_loop; pydeps: Qwen3.5 fast path
export PYTHONPATH="$C/train/pyhook:$C:$O/pydeps_verl090:${PYTHONPATH:-}"
export GYM_TURN_COST=${GYM_TURN_COST:-0.01} GYM_REWARD=${GYM_REWARD:-mse}
# simulator replicas per family: a JSON file that the rollout workers re-read when it changes
export GYM_PATIENT_ENDPOINTS_FILE=${GYM_PATIENT_ENDPOINTS_FILE:-$D/patient_endpoints.json}
mkdir -p "$HOME" "$D/runs/$RUN"
cd "$D/runs/$RUN"
echo "[grpo] run $RUN on $(hostname -s) cards $CUDA_VISIBLE_DEVICES model $MODEL data $D reward $GYM_REWARD turn cost $GYM_TURN_COST turn judge ${GYM_TURN_JUDGE:-none} under weight ${GYM_UNDER_WEIGHT:-1} joint rule ${GYM_JOINT_RULE:-groups} $(date -Is)"
exec python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
  data.train_files="$D/train.parquet" data.val_files="$D/val.parquet" \
  data.train_batch_size=32 data.max_prompt_length=1024 data.max_response_length=12288 \
  data.filter_overlong_prompts=True data.truncation=error \
  actor_rollout_ref.model.path="$MODEL" actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.lora_rank=64 actor_rollout_ref.model.lora_alpha=128 \
  actor_rollout_ref.model.target_modules=all-linear "actor_rollout_ref.model.exclude_modules='.*visual.*'" \
  actor_rollout_ref.model.lora.merge=True \
  actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.optim.weight_decay=0.0 \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=14336 \
  actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
  actor_rollout_ref.actor.use_torch_compile=False \
  "actor_rollout_ref.actor.checkpoint.save_contents=[model]" \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  actor_rollout_ref.rollout.max_model_len=14336 actor_rollout_ref.rollout.max_num_seqs=64 \
  actor_rollout_ref.rollout.enable_prefix_caching=True actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=28672 \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.agent.default_agent_loop=interview_agent \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$C/train/agent_loops.yaml" \
  actor_rollout_ref.rollout.agent.num_workers=8 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.3 actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  trainer.n_gpus_per_node="$NGPU" trainer.nnodes=1 trainer.total_epochs=1 trainer.critic_warmup=0 \
  trainer.save_freq=32 trainer.test_freq=16 trainer.val_before_train=True "trainer.logger=[console]" \
  trainer.project_name=interview-gym trainer.experiment_name="grpo_e006_$RUN" trainer.resume_mode=disable \
  trainer.default_local_dir="$D/runs/$RUN/ckpt" trainer.validation_data_dir="$D/runs/$RUN/val_dumps" \
  trainer.rollout_data_dir="$D/runs/$RUN/rollout_dumps" "$@"
