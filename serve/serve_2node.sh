#!/bin/bash
# Two-node SGLang endpoint (tp 16) inside the held allocation.
#   bash serve_2node.sh <name> <jobid> <port> (name: kimi-k26 only, for now)
# Registers outputs/interview-gym/endpoints/<name>.json; both srun steps are backgrounded; stop with serve_stop.sh <name>.
set -euo pipefail
NAME=$1; JOBID=$2; PORT=$3
ROOT=${IG_ROOT:?set IG_ROOT}
KIMI_ARGS="--reasoning-parser kimi_k2 --tool-call-parser kimi_k2 --mem-fraction-static 0.85 --context-length 32768"   # exactly the reference flags (+ context cap); the dev-x86-cu13 image rejects the newer weight-loader flags
case "$NAME" in
  kimi-k26-ep8)     MODEL=${IG_MODELS:?set IG_MODELS}/moonshotai/Kimi-K2.6; IMG=${IG_CONTAINERS:?set IG_CONTAINERS}/lmsysorg/sglang:dev-x86-cu13-20280128.sqsh;      ARGS="--ep 8 $KIMI_ARGS" ;;   # K2.6 with the ep8 recipe
  kimi-k26)         MODEL=${IG_MODELS:?set IG_MODELS}/moonshotai/Kimi-K2.6; IMG=${IG_CONTAINERS:?set IG_CONTAINERS}/lmsysorg/sglang:dev-x86-cu13-20280128.sqsh;      ARGS=$KIMI_ARGS ;;   # reference image, newer model
  kimi-k26-nightly) MODEL=${IG_MODELS:?set IG_MODELS}/moonshotai/Kimi-K2.6; IMG=${IG_CONTAINERS:?set IG_CONTAINERS}/lmsysorg/sglang:nightly-dev-20260219-46226798.sqsh; ARGS=$KIMI_ARGS ;;   # newer image
  *) echo "unknown $NAME"; exit 2 ;;
esac
MOUNTS=${IG_MOUNTS:?set IG_MOUNTS, e.g. /data:/data,/dev/shm:/dev/shm}
nodes=($(scontrol show hostnames "$(squeue -h -j $JOBID -o '%N')")); HEAD=${nodes[0]}; WORKER=${nodes[1]}
HEAD_IP=$(srun --jobid=$JOBID --overlap -w $HEAD -N 1 --ntasks=1 hostname --ip-address | awk '{print $1}')
mkdir -p $ROOT/logs/serve $ROOT/outputs/interview-gym/endpoints
LOG=$ROOT/logs/serve/${NAME}_2node_${PORT}.log
echo "[serve2] $NAME head=$HEAD ($HEAD_IP) worker=$WORKER port=$PORT" | tee -a $LOG
COMMON="python3 -m sglang.launch_server --model $MODEL --tp 16 --dist-init-addr ${HEAD_IP}:20000 --nnodes 2 --trust-remote-code $ARGS --host 0.0.0.0 --port $PORT"
nohup srun --jobid=$JOBID --overlap -w $HEAD -N 1 --ntasks=1 --container-image=$IMG --container-mounts=$MOUNTS --no-container-mount-home \
  bash -c "export NO_PROXY=0.0.0.0,localhost,127.0.0.1 no_proxy=0.0.0.0,localhost,127.0.0.1 HF_HUB_OFFLINE=1; exec $COMMON --node-rank 0" >> $LOG 2>&1 &
P0=$!; sleep 20
nohup srun --jobid=$JOBID --overlap -w $WORKER -N 1 --ntasks=1 --container-image=$IMG --container-mounts=$MOUNTS --no-container-mount-home \
  bash -c "export NO_PROXY=0.0.0.0,localhost,127.0.0.1 no_proxy=0.0.0.0,localhost,127.0.0.1 HF_HUB_OFFLINE=1; exec $COMMON --node-rank 1" >> $LOG 2>&1 &
P1=$!
cat > $ROOT/outputs/interview-gym/endpoints/$NAME.json <<EOF
{"name": "$NAME", "host": "$HEAD", "port": $PORT, "base_url": "http://$HEAD:$PORT/v1", "model": "$MODEL", "engine": "sglang", "gpus": "0-7 x 2 nodes", "srun_pid": $P0, "srun_pid_worker": $P1, "jobid": $JOBID, "started": "$(date -Is)"}
EOF
echo "[serve2] launched head pid $P0 worker pid $P1; wait with: bash serve/wait_ready.sh $NAME 2400"
