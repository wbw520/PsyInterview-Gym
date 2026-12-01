#!/bin/bash
# SFT cold start of the interviewer policy. Runs INSIDE the verl container on a held node:
#   srun --jobid=<node job> --overlap -w <node> -N 1 --ntasks=1 --container-image=<verl.sqsh> \
#        --container-mounts=$IG_MOUNTS --no-container-mount-home \
#        bash -c "export CUDA_VISIBLE_DEVICES=4,5,6,7; bash train/sft_e005.sh [hydra overrides...]"
# A checkpoint holds the whole model (18 GB) even for a LoRA run: only the latest one is kept (KEEP_CKPT=<n> for more; the
# runs left 5 x 18 GB each). After train/merge_ckpt.sh the adapter is in merged.export/ and the checkpoint can be deleted.
# Base model: Qwen3.5-9B through a directory of symlinks whose chat template is the policy's plain ChatML
# (outputs/interview-gym/sft_e005/Qwen3.5-9B-chatml; weights stay on /store). LoRA on the language model only.
set -euo pipefail
R=${IG_ROOT:?set IG_ROOT}
BASE_DIR=${BASE_DIR:-$R/outputs/interview-gym/sft_e005/Qwen3.5-9B-chatml}     # shared base (symlinks + plain ChatML template); Qwen3.5-4B-chatml
O=${SFT_ROOT:-$R/outputs/interview-gym/sft_e005}                  # runs/ and the default data live here
RUN=${RUN:-r64_s1}
DATA=${DATA:-$O}            # directory with train.parquet / val.parquet (default: the teacher-target set)
# one card: the stock trainer; several cards: train/sft_entry.py (same trainer, CPU weight init on every rank)
NGPU=$(echo "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -c .)
unset ROCR_VISIBLE_DEVICES ZE_AFFINITY_MASK HIP_VISIBLE_DEVICES   # Slurm sets these in the step; verl refuses them next to CUDA_VISIBLE_DEVICES
if [ "$NGPU" -gt 1 ]; then ENTRY="$R/./train/sft_entry.py"; else ENTRY="-m verl.trainer.sft_trainer"; fi
# Qwen3.5's linear-attention layers fall back to a slow torch implementation unless flash-linear-attention and causal-conv1d
# are importable; they are installed for this container (python 3.12, torch 2.11, CUDA 13) under outputs/interview-gym/
# pydeps_verl090. FASTPATH=0 switches them off.
DEPS=$R/outputs/interview-gym/pydeps_verl090
if [ "${FASTPATH:-1}" = 1 ] && [ -d "$DEPS/fla" ]; then export PYTHONPATH="$DEPS:${PYTHONPATH:-}"; echo "[sft] fast path libraries on PYTHONPATH"; fi
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false HOME=/tmp/dp-home-$USER
mkdir -p "$HOME" "$O/runs/$RUN"
cd "$O/runs/$RUN"
# a free rendezvous port per run: two runs on one node otherwise collide on torchrun's default 29500
exec torchrun --nnodes=1 --nproc_per_node="$NGPU" --master_port="${MASTER_PORT:-$((29600 + RANDOM % 2000))}" $ENTRY \
  data.train_files="$DATA/train.parquet" data.val_files="$DATA/val.parquet" data.messages_key=messages \
  data.train_batch_size=32 data.micro_batch_size_per_gpu=2 data.max_token_len_per_gpu=12288 data.use_dynamic_bsz=True \
  data.pad_mode=no_padding data.max_length=12288 data.truncation=error data.num_workers=4 \
  model.path="$BASE_DIR" model.trust_remote_code=False model.use_remove_padding=True \
  model.lora_rank=64 model.lora_alpha=128 model.target_modules=all-linear "model.exclude_modules='.*visual.*'" \
  engine=fsdp engine.strategy=fsdp2 engine.model_dtype=bf16 \
  optim.lr=1e-4 optim.lr_scheduler_type=cosine optim.lr_warmup_steps_ratio=0.05 optim.weight_decay=0.0 optim.clip_grad=1.0 \
  trainer.total_epochs=${EPOCHS:-3} trainer.seed=1 "trainer.logger=[console]" \
  trainer.save_freq=after_each_epoch trainer.test_freq=after_each_epoch trainer.resume_mode=disable "checkpoint.save_contents=[model]" \
  trainer.max_ckpt_to_keep=${KEEP_CKPT:-1} \
  trainer.default_local_dir="$O/runs/$RUN/ckpt" trainer.project_name=interview-gym trainer.experiment_name="sft_$RUN" \
  trainer.n_gpus_per_node="$NGPU" "$@"
