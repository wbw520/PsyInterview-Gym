#!/bin/bash
# Run a training script INSIDE the verl container on the held node this is started on (the job runner job on a GPU host:
# `job submit --host <host> --gpu 4 -- bash train/run_in_container.sh train/sft_e005.sh [args]`). The the job runner assigns
# the cards (CUDA_VISIBLE_DEVICES); they are re-exported inside the step because Slurm rewrites them for srun steps.
set -euo pipefail
IMG=${IMG:-${IG_CONTAINERS:?set IG_CONTAINERS}/verl/verl-vllm024.dev2-verl-v0.9.0-llmetrics-b3f9fd2.sqsh}
C=$(cd "$(dirname "$0")/.." && pwd)
GPUS=${TRAIN_GPUS:-${CUDA_VISIBLE_DEVICES:?the job runner sets CUDA_VISIBLE_DEVICES}}   # TRAIN_GPUS: several cards for one run
HOST=$(hostname -s)
JOBID=$(squeue -h -u "$USER" -w "$HOST" -o '%i %j' | awk -v re="${IG_SLURM_JOB:-.}" '$2 ~ re {print $1; exit}')
SCRIPT=$1; shift
echo "[run_in_container] $SCRIPT on $HOST gpus=$GPUS job=$JOBID img=$(basename $IMG) RUN=${RUN:-} $(date -Is)"
exec srun --jobid="$JOBID" --overlap -w "$HOST" -N 1 --ntasks=1 --container-image="$IMG" \
  --container-mounts=$IG_MOUNTS --no-container-mount-home \
  bash -c "export CUDA_VISIBLE_DEVICES=$GPUS RUN=${RUN:-r64_s1} ${DATA:+DATA=$DATA} ${STEP:+STEP=$STEP} ${GYM_TURN_COST:+GYM_TURN_COST=$GYM_TURN_COST} ${GYM_REWARD:+GYM_REWARD=$GYM_REWARD} ${CKPT:+CKPT=$CKPT} ${BASE:+BASE=$BASE} ${OUT:+OUT=$OUT} ${SFT_ROOT:+SFT_ROOT=$SFT_ROOT} ${BASE_DIR:+BASE_DIR=$BASE_DIR} ${EPOCHS:+EPOCHS=$EPOCHS} ${MODEL:+MODEL=$MODEL} ${GYM_GROUP_SEED:+GYM_GROUP_SEED=$GYM_GROUP_SEED} ${GYM_TURN_JUDGE:+GYM_TURN_JUDGE=$GYM_TURN_JUDGE} ${GYM_UNDER_WEIGHT:+GYM_UNDER_WEIGHT=$GYM_UNDER_WEIGHT} ${GYM_SUICIDE_PENALTY:+GYM_SUICIDE_PENALTY=$GYM_SUICIDE_PENALTY} ${GYM_JOINT_RULE:+GYM_JOINT_RULE=$GYM_JOINT_RULE} ${GYM_PROMPT_VERSION:+GYM_PROMPT_VERSION=$GYM_PROMPT_VERSION}; cd $C && bash $C/$SCRIPT $*"
