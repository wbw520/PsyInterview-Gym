#!/bin/bash
# Stop endpoints started by serve.sh / serve_2node.sh: bash serve_stop.sh <name> [<name>...] or bash serve_stop.sh --all
ROOT=${IG_ROOT:?set IG_ROOT}; E=$ROOT/outputs/interview-gym/endpoints
if [ "${1:-}" = "--all" ]; then set -- $(ls $E | sed 's/\.json$//'); fi
for NAME in "$@"; do
  J=$E/$NAME.json; [ -f $J ] || continue
  for k in srun_pid srun_pid_worker; do
    PID=$(python3 -c "import json;print(json.load(open('$J')).get('$k',''))"); [ -n "$PID" ] && kill $PID 2>/dev/null && echo "[stop] $NAME $k $PID"
  done
  mv $J $J.stopped
done
sleep 10
