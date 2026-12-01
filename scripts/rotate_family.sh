#!/bin/bash
# One step of the node-2 rotation: stop the previous family set, start the next one, wait for it
# and for Kimi, then build + screen each given population (in parallel) and run the scripted interviewers on it
# (rater and SIGH-D judge = Kimi K2.6, the same configuration for every family).
#   bash rotate_family.sh <set to stop or -> <set to start> <n> <seed> "<pop dir>|<simulators>" ["<pop dir>|<simulators>"...]
#   a set may carry a node: fam_qg@<host> (the fourth node); '-' as the set to start = the family is already up
#   BUILD=build_final.sh: final-pool build with same-type replacement (default build_full2.sh)
#  PROBE=sighd3: checker probe with SIGH-D script v3
#   BASELINES_ONLY=1 TAG=_x: skip the build, re-run the scripted interviewers on the existing patients into baselines_*_x.jsonl; KINDS="..." picks the interviewers; BSEED sets their seed (default 1)
set -uo pipefail
DOWN=$1; UP=$2; N=$3; SEED=$4; shift 4
ROOT=${IG_ROOT:?set IG_ROOT}; C=$(cd "$(dirname "$0")/.." && pwd); cd $ROOT
SVC="python3 $C/scripts/svc.py"
echo "[rotate] $(date -Is): down=$DOWN up=$UP n=$N seed=$SEED pops=$*"
[ "$DOWN" != "-" ] && $SVC down $DOWN
[ "$UP" != "-" ] && $SVC up $UP
$SVC wait kimi --timeout 3600 || { echo "[rotate] kimi not ready"; exit 1; }
[ "$UP" != "-" ] && { $SVC wait $UP --timeout ${WAIT_TIMEOUT:-3600} || { echo "[rotate] $UP not ready"; exit 1; }; }
pids=()
for spec in "$@"; do
  POP=${spec%%|*}; SIMS=${spec#*|}
  (
    [ -z "${BASELINES_ONLY:-}" ] && bash $C/scripts/${BUILD:-build_full2.sh} $POP $N "$SIMS" $SEED --probe ${PROBE:-sighd} --balanced-factors > $POP.build.log 2>&1
    python3 $C/scripts/run_baselines.py --pop $POP --rater kimi-k26-ep8 --kinds ${KINDS:-no_question opening_only catch_all sighd_as_needed_sup2} \
      --patient-endpoints $SIMS --workers 32 --seed ${BSEED:-1} --tag "${TAG:-}" > $POP.baselines${TAG:-}.log 2>&1
    echo "[rotate] $POP done $(date -Is)"; tail -3 $POP.build.log; grep -v "^\[baselines\] [0-9]*/" $POP.baselines.log | tail -16
  ) &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
echo "[rotate] finished $(date -Is) rc=$rc"; exit $rc
