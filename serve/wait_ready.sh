#!/bin/bash
# Poll an endpoint registered by serve.sh until /v1/models answers (or a timeout); prints the served model ids.
#   bash wait_ready.sh <name> [timeout seconds, default 1800]
set -uo pipefail
NAME=$1; TIMEOUT=${2:-1800}
ROOT=${IG_ROOT:?set IG_ROOT}
J=$ROOT/outputs/interview-gym/endpoints/$NAME.json
URL=$(python3 -c "import json;print(json.load(open('$J'))['base_url'])")
TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT
t=0
until curl -sS -m 5 "$URL/models" > "$TMP" 2>/dev/null; do
  sleep 15; t=$((t+15)); [ $t -ge $TIMEOUT ] && { echo "[wait] $NAME not ready after ${TIMEOUT}s"; exit 1; }
done
echo "[wait] $NAME ready after ${t}s: $(python3 -c "import json;print([m['id'] for m in json.load(open('$TMP'))['data']])")"
