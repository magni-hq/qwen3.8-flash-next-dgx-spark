#!/usr/bin/env bash
# E02 (no restart): does the scheduler admit max_running_requests=6 at once? Plus real-text throughput at
# c=6 and a repeat of the GSM8K gate for its run-to-run noise.
#   - bench cells c=5, 6, 8 (1k random-word prompts) each with the server's own running/waiting counters
#     sampled every 0.25 s; cell start/end times go to cells.txt so samples map to cells
#   - accept.py on ShareGPT at c=6 (24 prompts)
#   - quality.py again (GSM8K-100)
set -euo pipefail
URL=${URL:?set URL to the rank-0 server, e.g. http://RANK0_HOST:30000}
KIT=${KIT:-$(cd "$(dirname "$0")" && pwd)}
MINE=${MINE:-$(cd "$(dirname "$0")" && pwd)}
OUT=$KIT/results/${1:-E02-slots-and-realtext}
mkdir -p "$OUT"
log() { printf '%s %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$OUT/run.log"; }

state=$(curl -s -m 10 "$URL/v1/loads" | python3 -c 'import json,sys; l=json.load(sys.stdin)["loads"][0]; print(l["num_running_reqs"], l["num_waiting_reqs"])')
[[ "$state" == "0 0" ]] || { log "ABORT: server busy ($state)"; exit 2; }

python3 "$MINE/loadwatch.py" "$URL" "$OUT/loads.csv" 900 0.25 &
WATCH=$!
trap 'kill $WATCH 2>/dev/null || true' EXIT
for cell in 800:5:20 800:6:24 800:8:24; do
  echo "start $cell $(date +%s.%N)" >> "$OUT/cells.txt"
  python3 "$KIT/bench.py" --url "$URL" --plan "$cell" --json "$OUT/bench-${cell//:/_}.json" 2>&1 | tee -a "$OUT/run.log"
  echo "end $cell $(date +%s.%N)" >> "$OUT/cells.txt"
done
echo "start accept-sharegpt-c6 $(date +%s.%N)" >> "$OUT/cells.txt"
python3 "$MINE/accept.py" --url "$URL" --prompts "$MINE/prompts-real.json" --sets sharegpt --n 24 --conc 6 \
  --json "$OUT/accept-sharegpt-c6.json" 2>&1 | tee -a "$OUT/run.log"
echo "end accept-sharegpt-c6 $(date +%s.%N)" >> "$OUT/cells.txt"
kill $WATCH 2>/dev/null || true
log "quality repeat"
python3 "$KIT/quality.py" "$URL" "$OUT/quality-repeat.json" 2>&1 | tee -a "$OUT/run.log"
log "done"
