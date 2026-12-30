#!/usr/bin/env bash
# E03 (no restart): the brief's high-concurrency cells on the untouched server (max-running 6), with the
# scheduler's own counters; the "before" for the capacity lever.
set -euo pipefail
URL=${URL:?set URL to the rank-0 server}; KIT=${KIT:-$(cd "$(dirname "$0")" && pwd)}; MINE=${MINE:-$(cd "$(dirname "$0")" && pwd)}
OUT=$KIT/results/E03-highconc-untouched; mkdir -p "$OUT"
state=$(curl -s -m 10 "$URL/v1/loads" | python3 -c 'import json,sys; l=json.load(sys.stdin)["loads"][0]; print(l["num_running_reqs"], l["num_waiting_reqs"])')
[[ "$state" == "0 0" ]] || { echo "ABORT: server busy ($state)"; exit 2; }
python3 "$MINE/loadwatch.py" "$URL" "$OUT/loads.csv" 600 0.5 &
W=$!; trap 'kill $W 2>/dev/null || true' EXIT
python3 "$KIT/bench.py" --url "$URL" --plan 800:16:48,800:32:96 --json "$OUT/bench.json" 2>&1 | tee "$OUT/bench.log"
echo "done $(date -u +%H:%M:%SZ)"
