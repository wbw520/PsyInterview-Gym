#!/bin/bash
# Start one OpenAI-compatible endpoint inside the held node allocation (srun --overlap), on chosen GPUs of one node.
#
#   bash serve.sh <name> <jobid> <node-index> <gpus e.g. 0 or 0,1 or 0-7> <port>
#
# <name> picks model path, container and engine from the table below. The endpoint is
# registered in $ROOT/outputs/interview-gym/endpoints/<name>.json (host, port, model, pid file) so clients find it.
# Nothing here writes outside $ROOT; logs go to $ROOT/logs/serve/.
set -euo pipefail
NAME=$1; JOBID=$2; NODE=$3; GPUS=$4; PORT=$5
ROOT=${IG_ROOT:?set IG_ROOT}
M=${IG_MODELS:?set IG_MODELS}
MOUNTS=${IG_MOUNTS:?set IG_MOUNTS, e.g. /data:/data,/dev/shm:/dev/shm}
case "$NAME" in
  qwen38-27b)   MODEL=${IG_STORE:?set IG_STORE}/hf_model/Qwen3.8-27B;            IMG=${IG_CONTAINERS:?set IG_CONTAINERS}/lmsysorg/sglang:qwen38.sqsh;                 ENGINE=sglang; EXTRA="--mem-fraction-static 0.88" ;;
  qwen38-27b-2) MODEL=${IG_STORE:?set IG_STORE}/hf_model/Qwen3.8-27B;            IMG=${IG_CONTAINERS:?set IG_CONTAINERS}/lmsysorg/sglang:qwen38.sqsh;                 ENGINE=sglang; EXTRA="--mem-fraction-static 0.88" ;;   # replica
  gemma4-31b-2) MODEL=${IG_STORE:?set IG_STORE}/hf_model/gemma-4-31B-it;         IMG=${IG_CONTAINERS:?set IG_CONTAINERS}/lmsysorg/sglang:v0.5.13.post1-cu130.sqsh;   ENGINE=sglang; EXTRA="--mem-fraction-static 0.88" ;;   # replica
  gemma4-31b)   MODEL=${IG_STORE:?set IG_STORE}/hf_model/gemma-4-31B-it;         IMG=${IG_CONTAINERS:?set IG_CONTAINERS}/lmsysorg/sglang:v0.5.13.post1-cu130.sqsh;   ENGINE=sglang; EXTRA="--mem-fraction-static 0.88" ;;
  glm53-flash)  MODEL=$M/zai-org/GLM-5.3-Flash;                               IMG=${IG_CONTAINERS:?set IG_CONTAINERS}/lmsysorg/sglang:glm-5.3-flash.sqsh;          ENGINE=sglang; EXTRA="--mem-fraction-static 0.70" ;;
  deepseek-v4f) MODEL=$M/deepseek-ai/DeepSeek-V4-Flash;                       IMG=${IG_CONTAINERS:?set IG_CONTAINERS}/vllm/vllm-openai:deepseekv4-cu130.sqsh;      ENGINE=vllm;   EXTRA="--gpu-memory-utilization 0.90 --max-model-len 16384 --kv-cache-dtype fp8" ;;   # narrative GENERATOR; 4 cards (tp 4); vLLM requires fp8 KV cache for DeepseekV4
  kimi-k26)     MODEL=$M/moonshotai/Kimi-K2.6;                                IMG=${IG_CONTAINERS:?set IG_CONTAINERS}/lmsysorg/sglang:kimi-k3-cu12.sqsh;           ENGINE=sglang; EXTRA="--mem-fraction-static 0.85" ;;   # 2 nodes: use serve_2node.sh
  kimi-k26-fp8) MODEL=$M/moonshotai/Kimi-K2.6;                                IMG=${IG_CONTAINERS:?set IG_CONTAINERS}/lmsysorg/sglang:kimi-k3-cu12.sqsh;           ENGINE=sglang; EXTRA="--mem-fraction-static 0.93 --context-length 16384" ;;   # READER on ONE node: the checkpoint is already compressed-tensors quantised (555 GB); tight fit, experimental
  *) echo "unknown name $NAME"; exit 2 ;;
esac
if [[ "$GPUS" == *-* ]]; then TP=$(( ${GPUS#*-} - ${GPUS%-*} + 1 )); GPUS=$(seq -s, ${GPUS%-*} ${GPUS#*-}); else TP=$(echo "$GPUS" | tr ',' '\n' | grep -c .); fi
NODELIST=$(squeue -h -j "$JOBID" -o '%N'); HOST=$(scontrol show hostnames "$NODELIST" | sed -n "$((NODE+1))p")
mkdir -p "$ROOT/logs/serve" "$ROOT/outputs/interview-gym/endpoints"
LOG=$ROOT/logs/serve/${NAME}_${HOST}_${PORT}.log
echo "[serve] $NAME on $HOST gpus=$GPUS tp=$TP port=$PORT engine=$ENGINE" | tee -a "$LOG"

if [ "$ENGINE" = sglang ]; then
  CMD="python3 -m sglang.launch_server --model-path $MODEL --tp-size $TP --host 0.0.0.0 --port $PORT --trust-remote-code $EXTRA"
else
  CMD="python3 -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name $NAME --tensor-parallel-size $TP --host 0.0.0.0 --port $PORT --trust-remote-code $EXTRA"
fi
# No --gpus-per-task: an overlap step then inherits all 8 GPUs and Slurm does NOT rewrite CUDA_VISIBLE_DEVICES, so the
# PHYSICAL indices in $GPUS are set inside the step.
nohup srun --jobid="$JOBID" --overlap -w "$HOST" -N 1 --ntasks=1 \
  --container-image="$IMG" --container-mounts="$MOUNTS" --no-container-mount-home \
  bash -c "export CUDA_VISIBLE_DEVICES=$GPUS HF_HUB_OFFLINE=1; nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader -i $GPUS; exec $CMD" >> "$LOG" 2>&1 &
PID=$!
cat > "$ROOT/outputs/interview-gym/endpoints/$NAME.json" <<EOF
{"name": "$NAME", "host": "$HOST", "port": $PORT, "base_url": "http://$HOST:$PORT/v1", "model": "$MODEL", "engine": "$ENGINE", "gpus": "$GPUS", "srun_pid": $PID, "jobid": $JOBID, "started": "$(date -Is)"}
EOF
echo "[serve] launched (srun pid $PID); wait for 'ready' with: bash serve/wait_ready.sh $NAME"
