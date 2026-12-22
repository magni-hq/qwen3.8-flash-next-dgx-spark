#!/usr/bin/env bash
# v_bench.sh: boot a config on the Vast box and run bench.py only (relative prefill/decode reads between arms
# of this box; absolute speed never transfers to the Sparks).
#   v_bench.sh NAME PLAN [ENV=VAL ...] -- [extra sglang args...]
set -uo pipefail
K=/root/kit
NAME=${1:?NAME}; PLAN=${2:?PLAN}; shift 2
ENVS=()
while [[ $# -gt 0 && "$1" != "--" ]]; do ENVS+=("$1"); shift; done
[[ "${1:-}" == "--" ]] && shift
OUT=/root/runs/$NAME; mkdir -p "$OUT"
for e in "${ENVS[@]}"; do export "$e"; done
if ! bash "$K/vserve.sh" start "$NAME" "$@" > "$OUT/boot.txt" 2>&1; then
  { echo "BOOT FAILED"; tail -40 "$OUT/server.log"; } > "$OUT/result.txt"; cat "$OUT/result.txt"; exit 3
fi
python3 "$K/bench.py" --url http://127.0.0.1:30000 --plan "$PLAN" --json "$OUT/bench.json" > "$OUT/bench.log" 2>&1
bash "$K/vserve.sh" stop >> "$OUT/boot.txt" 2>&1
{ grep ready "$OUT/boot.txt"; cat "$OUT/bench.log"; } > "$OUT/result.txt"
cat "$OUT/result.txt"
