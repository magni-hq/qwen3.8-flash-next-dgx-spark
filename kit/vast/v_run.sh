#!/usr/bin/env bash
# v_run.sh: one correctness arm on the Vast box: boot a config, then GSM8K-100 and real-text acceptance.
#   v_run.sh NAME [ENV=VAL ...] -- [extra sglang args...]
# Writes /root/runs/NAME/{cmd.txt,server.log,ready.txt,quality.json,accept-c1.json,result.txt}; always stops
# the server it started. Exit 3 = boot failed (log tail in result.txt).
set -uo pipefail
K=/root/kit
NAME=${1:?NAME}; shift
ENVS=()
while [[ $# -gt 0 && "$1" != "--" ]]; do ENVS+=("$1"); shift; done
[[ "${1:-}" == "--" ]] && shift
OUT=/root/runs/$NAME; mkdir -p "$OUT"
URL=http://127.0.0.1:30000

for e in "${ENVS[@]}"; do export "$e"; done
printf '%s\n' "${ENVS[@]}" > "$OUT/env.txt"
if ! bash "$K/vserve.sh" start "$NAME" "$@" > "$OUT/boot.txt" 2>&1; then
  { echo "BOOT FAILED"; tail -60 "$OUT/server.log"; } > "$OUT/result.txt"
  cat "$OUT/result.txt"; exit 3
fi
cat "$OUT/boot.txt"
grep -h "flashnext-fp8-dense\|hot token\|token map\|Traceback\|Error" "$OUT/server.log" | head -12 > "$OUT/overlay-lines.txt" || true
python3 "$K/quality.py" "$URL" "$OUT/quality.json" > "$OUT/quality.log" 2>&1
python3 "$K/accept.py" --url "$URL" --prompts "$K/prompts-real.json" --json "$OUT/accept-c1.json" --n 16 \
  > "$OUT/accept.log" 2>&1
bash "$K/vserve.sh" stop >> "$OUT/boot.txt" 2>&1
{ cat "$OUT/boot.txt" | grep ready; cat "$OUT/quality.log"; grep -E "^(gsm8k|sharegpt|\[check\])" "$OUT/accept.log"; } \
  > "$OUT/result.txt"
cat "$OUT/result.txt"
