#!/usr/bin/env bash
# vserve.sh: the flashnext server on the Vast correctness box (2x RTX PRO 6000, TP2 inside one box).
# Same image and flags as the Sparks minus the two-node and RoCE parts; it answers boots, quality and
# acceptance, never speed (sm_120 GDDR7 at ~1.4 TB/s is not a GB10).
#
#   vserve.sh start NAME [extra sglang args...]   start, wait for /health_generate, log to /root/runs/NAME/
#   vserve.sh stop                                stop the server this script started (pid + start-time check)
#   vserve.sh fetch                               download the checkpoint revision the Sparks serve
set -euo pipefail
MODEL=RadixArk/Qwen3.8-Flash-Next-NVFP4
REV=7b719225242aacd3dbd3f9407468c2ee9a9d2594
STATE=/root/runs/server.pid   # "PID STARTTIME NAME" of the setsid leader
PORT=30000

BASE_ARGS=(--model-path "$MODEL" --trust-remote-code --tp-size 2
  --quantization modelopt_fp4 --fp4-gemm-backend flashinfer_cutlass --page-size 64
  --mamba-scheduler-strategy extra_buffer --mamba-track-interval 64
  --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
  --chunked-prefill-size 4096 --max-running-requests 6 --context-length 262144 --max-total-tokens 600000
  --mem-fraction-static 0.80 --ple-offload-embedding --cuda-graph-max-bs 8 --disable-cuda-graph-padding
  --disable-radix-cache --sampling-backend pytorch --enforce-disable-flashinfer-allreduce-fusion
  --enable-linear-replayssm-spec --default-chat-template-kwargs '{"enable_thinking": false}'
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --host 127.0.0.1 --port $PORT)

starttime() { awk '{print $22}' "/proc/$1/stat" 2>/dev/null; }

case "${1:-}" in
fetch)
  mkdir -p /root/runs
  t0=$(date +%s)
  # huggingface-cli is deprecated in this image (prints help and does nothing); hf is the working CLI
  if ! hf download "$MODEL" --revision "$REV" --max-workers 16 > /root/runs/fetch.log 2>&1; then
    echo "FETCH FAILED after $(( $(date +%s) - t0 )) s:"; tail -5 /root/runs/fetch.log; exit 1
  fi
  # A download by commit hash writes no refs/main, and HF_HUB_OFFLINE then cannot resolve the model id
  # (LocalEntryNotFoundError at boot). The Sparks' cache maps main to this revision; mirror it.
  CACHE=/root/.cache/huggingface/hub/models--${MODEL//\//--}
  mkdir -p "$CACHE/refs" && printf %s "$REV" > "$CACHE/refs/main"
  HF_HUB_OFFLINE=1 python3 -c "from transformers.utils.hub import cached_file; cached_file('$MODEL', 'config.json')" \
    || { echo "FETCH INCOMPLETE: offline lookup of $MODEL still fails"; exit 1; }
  echo "fetched in $(( $(date +%s) - t0 )) s: $(du -sh /root/.cache/huggingface/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4 | cut -f1)"
  ;;
start)
  NAME=${2:?NAME}; shift 2
  [[ -f $STATE ]] && { echo "a server is recorded in $STATE; stop it first" >&2; exit 1; }
  OUT=/root/runs/$NAME; mkdir -p "$OUT"
  # VSERVE_DROP="--flag ..." removes baseline flags (with their value); appended args override valued flags
  ARGS=()
  skip_value=0
  for a in "${BASE_ARGS[@]}"; do
    if (( skip_value )); then skip_value=0; [[ "$a" != --* ]] && continue; fi
    if [[ " ${VSERVE_DROP:-} " == *" $a "* ]]; then skip_value=1; continue; fi
    ARGS+=("$a")
  done
  printf '%q ' sglang serve "${ARGS[@]}" "$@" > "$OUT/cmd.txt"; echo >> "$OUT/cmd.txt"
  HF_HUB_OFFLINE=1 setsid sglang serve "${ARGS[@]}" "$@" > "$OUT/server.log" 2>&1 < /dev/null &
  pid=$!
  echo "$pid $(starttime $pid) $NAME" > "$STATE"
  t0=$(date +%s)
  until curl -sf -m 5 "http://127.0.0.1:$PORT/health_generate" > /dev/null; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "BOOT FAILED after $(( $(date +%s) - t0 )) s; log tail:"; tail -40 "$OUT/server.log"; rm -f "$STATE"; exit 3
    fi
    sleep 5
  done
  echo "ready in $(( $(date +%s) - t0 )) s ($NAME)" | tee "$OUT/ready.txt"
  ;;
stop)
  [[ -f $STATE ]] || { echo "no server recorded"; exit 0; }
  read -r pid st name < "$STATE"
  if [[ "$(starttime "$pid")" == "$st" ]]; then
    kill -TERM -- "-$pid" 2>/dev/null || true   # the setsid leader's group: only what this script started
    for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && kill -KILL -- "-$pid" 2>/dev/null || true
    echo "stopped $name (pid $pid)"
  else
    echo "pid $pid is no longer the server this script started; nothing signalled"
  fi
  rm -f "$STATE"
  ;;
*) echo "usage: vserve.sh fetch | start NAME [args] | stop" >&2; exit 1 ;;
esac
