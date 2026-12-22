#!/usr/bin/env bash
# fx.sh: measure the live flashnext server from the rank-1 node (plain script; no agent tooling on the box).
#
#   fx.sh snapshot RUN            server + host state into results/RUN/ (no load)
#   fx.sh measure  RUN [PLAN]     bench.py PLAN + quality.py GSM8K-100 + real-text acceptance, with
#                                 1 s GPU/memory telemetry; waits until the server is idle first
#   fx.sh accept   RUN [CONC]     real-text acceptance only
#
# Results: /tmp/flashnext-bench/results/RUN/ (one folder per run; summary.txt is the human line).
set -euo pipefail

KIT=${KIT:-/tmp/flashnext-bench}  # the bench client (bench.py, quality.py; not in this repo); results/ lands here
MINE=${MINE:-/tmp/flashnext}  # this kit (fx.sh, accept.py, prompts-real.json)
URL=${URL:?set URL to the rank-0 server, e.g. http://RANK0_HOST:30000}
DEFAULT_PLAN="800:1:4,800:2:8,800:4:12,800:6:18,6000:1:3,12000:1:2"

log() { printf '%s %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$OUT/fx.log" >&2; }

loads() { curl -s -m 10 "$URL/v1/loads"; }

wait_idle() {  # others share this server: never start a timed run on top of their traffic
  local deadline=$(( $(date +%s) + ${IDLE_WAIT_S:-900} )) state
  while :; do
    state=$(loads | python3 -c 'import json,sys; l=json.load(sys.stdin)["loads"][0]; print(l["num_running_reqs"], l["num_waiting_reqs"])' 2>/dev/null || echo "down")
    [[ "$state" == "0 0" ]] && { log "server idle"; return 0; }
    (( $(date +%s) > deadline )) && { log "ABORT: server not idle after ${IDLE_WAIT_S:-900}s (state: $state)"; exit 2; }
    log "waiting for idle server (running/waiting: $state)"
    sleep 15
  done
}

telemetry_start() {
  nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu,clocks_event_reasons.active \
    --format=csv,noheader -lms 1000 > "$OUT/telemetry-gpu.csv" 2>/dev/null &
  TPID_GPU=$!
  ( while :; do
      printf '%s %s\n' "$(date -u +%H:%M:%S)" "$(awk '/MemAvailable|MemFree/ {printf "%s=%d ", $1, $2/1048576}' /proc/meminfo)"
      sleep 2
    done ) > "$OUT/telemetry-mem.txt" &
  TPID_MEM=$!
  trap 'kill $TPID_GPU $TPID_MEM 2>/dev/null || true' EXIT
}

snapshot() {
  log "snapshot -> $OUT"
  docker inspect flashnext > "$OUT/docker-inspect.json"
  curl -s -m 20 "$URL/get_server_info" > "$OUT/get_server_info.json"
  curl -s -m 20 "$URL/get_model_info" > "$OUT/get_model_info.json"
  loads > "$OUT/v1-loads.json"
  nvidia-smi > "$OUT/nvidia-smi.txt"
  nvidia-smi -q > "$OUT/nvidia-smi-q.txt"
  timeout 120 docker exec flashnext pip list > "$OUT/pip-list.txt" 2>&1 || log "pip list failed (see pip-list.txt)"
  docker logs flashnext 2>&1 | grep -v "NCCL INFO" > "$OUT/rank1-log-no-nccl.txt" || true
  docker logs flashnext 2>&1 | grep "NCCL INFO" > "$OUT/rank1-log-nccl.txt" || true
  { uname -a; cat /etc/os-release; free -g; cat /proc/meminfo; } > "$OUT/host.txt"
  ps -eo user,pid,lstart,args | grep -E "serve-rank|docker run" | grep -v grep > "$OUT/launcher-ps.txt" || true
  log "snapshot done"
}

accept() {
  python3 "$MINE/accept.py" --url "$URL" --prompts "$MINE/prompts-real.json" --json "$OUT/accept-c${1}.json" \
    --conc "$1" --n "${ACCEPT_N:-16}" 2>&1 | tee "$OUT/accept-c${1}.log"
}

measure() {
  local plan=${1:-$DEFAULT_PLAN}
  wait_idle
  loads > "$OUT/loads-pre.json"
  curl -s -m 20 "$URL/get_server_info" > "$OUT/get_server_info.json"
  telemetry_start
  # A fresh boot pays one-time JIT/autotune on its first long prompt (Vast A/B: 7k TTFT 2.2 s cold vs 0.55 s
  # warm), which would land inside the first timed cell; one untimed pass over the long cells absorbs it.
  log "warm-up: one untimed pass of the long-prompt cells"
  python3 "$KIT/bench.py" --url "$URL" --plan "6000:1:1,12000:1:1" --out 16 --json "$OUT/warmup.json" > "$OUT/warmup.log" 2>&1 \
    || log "warm-up failed (see warmup.log)"
  log "bench plan $plan"
  python3 "$KIT/bench.py" --url "$URL" --plan "$plan" --json "$OUT/bench.json" 2>&1 | tee "$OUT/bench.log"
  log "quality GSM8K-100"
  python3 "$KIT/quality.py" "$URL" "$OUT/quality.json" 2>&1 | tee "$OUT/quality.log"
  log "real-text acceptance c=1"
  accept 1
  loads > "$OUT/loads-post.json"
  log "measure done"
}

cmd=${1:?usage: fx.sh snapshot|measure|accept RUN [ARG]}
RUN=${2:?RUN name required}
OUT=$KIT/results/$RUN
mkdir -p "$OUT"
case "$cmd" in
  snapshot) snapshot ;;
  measure)  measure "${3:-}" ;;
  accept)   wait_idle; telemetry_start; accept "${3:-1}" ;;
  *) echo "unknown command $cmd" >&2; exit 1 ;;
esac
