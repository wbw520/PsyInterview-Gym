#!/bin/bash
# Foreground server launcher for `research.py service start`.
#  run_server.sh <name> one-node server on the cards the job runner assigned (CUDA_VISIBLE_DEVICES)
#   run_server.sh <name> --rank <0|1> two-node server (models.json "nodes": 2): rank 0 = head on node 0 of the allocation
# The the job runner holds the cards, probes readiness and stops the service (SIGHUP over ssh -> srun cancels the step).
set -euo pipefail
NAME=$1; RANK=${3:-}
ROOT=${IG_ROOT:?set IG_ROOT}
SPEC=$(cd "$(dirname "$0")" && pwd)/models.json
get() { python3 -c "import json,sys; print(json.load(open('$SPEC'))['$NAME'].get('$1',''))"; }
MODEL=$(get model); IMG=$(get img); ENGINE=$(get engine); EXTRA=$(get extra); PORT=$(get port)
GPUS=${CUDA_VISIBLE_DEVICES:?the job runner sets CUDA_VISIBLE_DEVICES}
TP=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
HOST=$(hostname -s)
JOBID=$(squeue -h -u "$USER" -w "$HOST" -o '%i %j' | awk -v re="${IG_SLURM_JOB:-.}" '$2 ~ re {print $1; exit}')   # this project's node job on THIS node
MOUNTS=${IG_MOUNTS:?set IG_MOUNTS, e.g. /data:/data,/dev/shm:/dev/shm}
if [ -n "$RANK" ]; then
  # head = node <"head" in models.json, default 0> of this node's job: a second two-node server in the SAME job (kimi3 on a second job
  # nodes 2+3) must not rendezvous at node 0, where the first server's store listens on the same port
  HI=$(get head); nodes=($(scontrol show hostnames "$(squeue -h -j $JOBID -o '%N')")); HEAD=${nodes[${HI:-0}]}
  HEAD_IP=$(getent ahostsv4 "$HEAD" | head -1 | awk '{print $1}')
  CMD="python3 -m sglang.launch_server --model $MODEL --tp 16 --dist-init-addr ${HEAD_IP}:20000 --nnodes 2 --node-rank $RANK --trust-remote-code $EXTRA --host 0.0.0.0 --port $PORT"
  ENVS="export NO_PROXY=0.0.0.0,localhost,127.0.0.1 no_proxy=0.0.0.0,localhost,127.0.0.1"
elif [ "$ENGINE" = sglang ]; then
  CMD="python3 -m sglang.launch_server --model-path $MODEL --tp-size $TP --host 0.0.0.0 --port $PORT --trust-remote-code $EXTRA"; ENVS=":"
else
  CMD="python3 -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name $NAME --tensor-parallel-size $TP --host 0.0.0.0 --port $PORT --trust-remote-code $EXTRA"; ENVS=":"
fi
echo "[run_server] $NAME on $HOST gpus=$GPUS tp=$TP port=$PORT rank=${RANK:--} job=$JOBID $(date -Is)"
# CUDA_VISIBLE_DEVICES is re-exported INSIDE the step: Slurm rewrites it for srun steps.
exec srun --jobid="$JOBID" --overlap -w "$HOST" -N 1 --ntasks=1 --container-image="$IMG" --container-mounts="$MOUNTS" --no-container-mount-home \
  bash -c "export CUDA_VISIBLE_DEVICES=$GPUS HF_HUB_OFFLINE=1; $ENVS; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i $GPUS; exec $CMD"
