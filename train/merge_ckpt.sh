#!/bin/bash
# verl FSDP checkpoint -> servable HF model. Runs INSIDE the verl container (train/run_in_container.sh).
#   SFT run: RUN=truth_lora [STEP=237] bash train/merge_ckpt.sh -> outputs/interview-gym/sft_e005/runs/$RUN/merged
#   any run: CKPT=<dir with model_world_size_*.pt> BASE=<model the run started from> OUT=<dir> bash train/merge_ckpt.sh
#              (GRPO: CKPT=.../ckpt/global_step_N/actor, BASE=the merged SFT policy)
# verl.model_merger joins the FSDP shards (for a LoRA run it only extracts the adapter); export_like_base.py then writes the
# tuned weights into the layout of BASE (LoRA: W + (alpha/r) B A; full-parameter: tensors replaced), which vLLM can load.
set -euo pipefail
C=$(cd "$(dirname "$0")/.." && pwd)
O=${SFT_ROOT:-${IG_ROOT:?set IG_ROOT}/outputs/interview-gym/sft_e005}
unset ROCR_VISIBLE_DEVICES ZE_AFFINITY_MASK HIP_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 HOME=/tmp/dp-home-$USER; mkdir -p "$HOME"
DEPS=${IG_ROOT:?set IG_ROOT}/outputs/interview-gym/pydeps_verl090
[ -d "$DEPS/fla" ] && export PYTHONPATH="$DEPS:${PYTHONPATH:-}"
if [ -z "${CKPT:-}" ]; then
  RUN=${RUN:?RUN or CKPT}
  STEP=${STEP:-$(cat "$O/runs/$RUN/ckpt/latest_checkpointed_iteration.txt")}
  CKPT=$O/runs/$RUN/ckpt/global_step_$STEP; OUT=${OUT:-$O/runs/$RUN/merged}
fi
BASE=${BASE:-${IG_ROOT:?set IG_ROOT}/outputs/interview-gym/sft_e005/Qwen3.5-9B-chatml}; OUT=${OUT:?OUT}; EXP=$OUT.export
echo "[merge] $CKPT (base $BASE) -> $OUT"
rm -rf "$EXP" "$OUT"
# for a LoRA-only checkpoint the merger writes the adapter and may then fail to rebuild the full model: tolerated
python3 -m verl.model_merger merge --backend fsdp --local_dir "$CKPT" --target_dir "$EXP" || [ -d "$EXP/lora_adapter" ]
if [ -d "$EXP/lora_adapter" ]; then
  rm -f "$EXP"/model*.safetensors
  python3 "$C/train/export_like_base.py" --base "$BASE" --adapter "$EXP/lora_adapter" --out "$OUT"
else
  python3 "$C/train/export_like_base.py" --base "$BASE" --tuned "$EXP" --out "$OUT"
  rm -f "$EXP"/model*.safetensors
fi
echo "$CKPT" > "$OUT/MERGED_FROM"
ls -la "$OUT" | awk '{print $5, $9}'
