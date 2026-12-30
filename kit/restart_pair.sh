#!/usr/bin/env bash
# restart_pair.sh: restart the two-node flashnext server on a config, measure it, and roll back by itself
# on any failure. Runs ON the rank-1 node under nohup, so a laptop that sleeps mid-restart never leaves the server down.
#
#   restart_pair.sh NAME CFG_DIR [PLAN]      CFG_DIR holds serve-rank0.sh + serve-rank1.sh from mkcmd.py
#   restart_pair.sh rollback                 put the reference baseline back on both nodes and verify it
#
# Exit: 0 config up and measured | 1 nothing stopped (usage, another run, preflight) | 2 config failed,
#       baseline back and verified | 3 baseline back, args NOT verified | 4 ROLLBACK FAILED (down or unknown)
#       | 5 config up, measure failed or interrupted
# Needs HEAD_SSH: the command that runs a shell on the head (rank 0), e.g. "ssh -o BatchMode=yes user@RANK0_HOST".
# Every step is logged to results/NAME/restart.log; a failed boot keeps both ranks' log tails.
set -uo pipefail
MINE=${MINE:-$(cd "$(dirname "$0")" && pwd)}        # overridable only so a sandbox can rehearse the control flow
RES=${RES:-${KIT:-$MINE}/results}
BASE=${BASE:-$MINE/cfg/baseline}           # mkcmd.py with an empty diff (byte-identical to the reference launcher)
URL=${URL:?set URL to the rank-0 server, e.g. http://RANK0_HOST:30000}
BOOT_TIMEOUT_S=${BOOT_TIMEOUT_S:-1500}
POLL_S=${POLL_S:-10}
DEAD_AFTER_S=${DEAD_AFTER_S:-120}           # past the docker start, a missing container means it died
CMD_TIMEOUT_S=${CMD_TIMEOUT_S:-60}          # bound on any one ssh or docker call: a wedged daemon never holds us
MEASURE_TIMEOUT_S=${MEASURE_TIMEOUT_S:-14400}
: "${HEAD_SSH:?set HEAD_SSH to the command that reaches the head}"
exec 9>> "$MINE/restart.lock" && flock -n 9 || { echo "restart_pair.sh: another run holds $MINE/restart.lock; nothing done" >&2; exit 1; }

log() { printf '%s %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$OUT/restart.log" >&2; }
head_sh() { timeout -k 5 "$CMD_TIMEOUT_S" $HEAD_SSH "$@" 9>&-; }   # 9>&-: an ssh ControlPersist master must not keep the lock
dk() { timeout -k 5 "$CMD_TIMEOUT_S" docker "$@" 9>&-; }
alive() { local i; for i in 1 2 3; do curl -sf -m 30 "$URL/health_generate" > /dev/null && return 0; sleep "$POLL_S"; done; return 1; }

PHASE=idle
on_signal() {
  case $PHASE in
    boot) PHASE=signalled; log "SIGNAL after the stop: rolling back"; keep_tails; rollback; local rc=$?; exit $(( rc == 0 ? 2 : rc )) ;;
    rollback|signalled) log "signal ignored: rollback in progress" ;;
    up) log "SIGNAL during the measure: the server stays on the config"; exit 5 ;;
    *) log "SIGNAL before the stop: nothing stopped"; exit 1 ;;
  esac
}

stop_both() {  # fails unless both nodes are confirmed to run no flashnext container
  log "stopping flashnext on both nodes"
  local try r0 r1
  for try in 1 2; do
    dk rm -f flashnext > /dev/null 2>&1
    head_sh 'docker rm -f flashnext >/dev/null 2>&1 || true' < /dev/null
    r1=$(dk ps -q -f name=^flashnext$) || r1="(docker ps failed)"
    r0=$(head_sh 'docker ps -q -f name=^flashnext$' < /dev/null) || r0="(head did not answer)"
    [[ -z $r0 && -z $r1 ]] && return 0
    log "stop not confirmed (try $try): rank0 '${r0}', rank1 '${r1}'"
  done
  log "STOP FAILED"; return 1
}

preflight() {  # $1 = config dir; runs while the old server still serves, so a bad config never takes it down
  local d
  for d in "$1" "$BASE"; do  # the rollback target too: a broken baseline is found before anything stops
    [[ -f "$d/serve-rank0.sh" && -f "$d/serve-rank1.sh" ]] || { log "PREFLIGHT: $d lacks serve scripts"; return 1; }
    bash -n "$d/serve-rank0.sh" && bash -n "$d/serve-rank1.sh" || { log "PREFLIGHT: serve scripts in $d do not parse"; return 1; }
  done
  head_sh true < /dev/null || { log "PREFLIGHT: the head does not answer"; return 1; }
  # files a config bind-mounts (overlays, token maps) must exist at the same path on both nodes
  local mounts src q h
  mounts=$(python3 -c 'import json, sys
m = json.load(open(sys.argv[1])).get("mount", [])
assert isinstance(m, list) and all(isinstance(x, str) and ":" in x for x in m), f"mount is not a list of SRC:DST strings: {m!r}"
print("\n".join(x.split(":")[0] for x in m))' "$1/diff.json" 2>&1) \
    || { log "PREFLIGHT: cannot read the mount list of $1/diff.json: ${mounts##*$'\n'}"; return 1; }
  while IFS= read -r src <&3; do  # all present first, so a refusal copies nothing
    [[ -z $src || ( -f $src && -r $src ) ]] || { log "PREFLIGHT: mounted file missing or unreadable on this node: $src"; return 1; }
  done 3<<< "$mounts"
  while IFS= read -r src <&3; do
    [[ -n $src ]] || continue
    q=$(printf %q "$src"); h=$(sha256sum < "$src" | cut -d' ' -f1)
    # a new inode via mv: a running server that bind-mounts this path keeps the file it started with
    head_sh "mkdir -p $(printf %q "$(dirname "$src")") && cat > $q.new && mv -f $q.new $q" < "$src"
    [[ $h =~ ^[0-9a-f]{64}$ && "$(head_sh "sha256sum < $q" < /dev/null | cut -d' ' -f1)" == "$h" ]] \
      || { log "PREFLIGHT: mounted file differs on the head after copy: $src"; return 1; }
    log "preflight: $src on both nodes (sha256 matches)"
  done 3<<< "$mounts"
}

start_both() {  # $1 = dir with serve-rank0.sh / serve-rank1.sh; $2 = optional log suffix (rollback)
  log "starting $1 on both nodes"
  local s=${2:+-$2} h r0log; h=$(sha256sum < "$1/serve-rank0.sh" | cut -d' ' -f1)
  r0log=$(printf %q "$MINE/rank0-${OUT##*/}$s.log")   # one log per run on the head: no late writer of the last server lands in it
  head_sh "mkdir -p $MINE && cat > $MINE/serve-rank0.sh.new && mv -f $MINE/serve-rank0.sh.new $MINE/serve-rank0.sh" < "$1/serve-rank0.sh"
  [[ $h =~ ^[0-9a-f]{64}$ && "$(head_sh "sha256sum < $MINE/serve-rank0.sh" < /dev/null | cut -d' ' -f1)" == "$h" ]] \
    || { log "START FAILED: serve-rank0.sh did not reach the head intact"; return 1; }
  head_sh "setsid nohup bash $MINE/serve-rank0.sh > $r0log 2>&1 < /dev/null &" < /dev/null \
    || { log "START FAILED: the head did not launch rank 0"; return 1; }
  setsid nohup bash "$1/serve-rank1.sh" > "$OUT/rank1$s.log" 2>&1 < /dev/null 9>&- &
}

wait_healthy() {
  local t0 unk=0; t0=$(date +%s)
  while (( $(date +%s) - t0 < BOOT_TIMEOUT_S )); do
    if curl -sf -m 10 "$URL/health_generate" > /dev/null; then log "healthy after $(( $(date +%s) - t0 )) s"; return 0; fi
    if (( $(date +%s) - t0 > DEAD_AFTER_S )); then
      local r0 r1
      if r0=$(head_sh 'docker ps -q -f name=^flashnext$' < /dev/null) && r1=$(dk ps -q -f name=^flashnext$); then
        unk=0; [[ -z "$r0" || -z "$r1" ]] && { log "a rank exited (rank0 '${r0}', rank1 '${r1}')"; return 1; }
      elif (( ++unk >= 3 )); then
        log "dead check: docker ps failed on a node 3 times in a row"; return 1
      else
        log "dead check: docker ps did not answer on a node (not counted as an exit)"
      fi
    fi
    sleep "$POLL_S"
  done
  log "not healthy after ${BOOT_TIMEOUT_S} s"; return 1
}

keep_tails() {  # $1 = optional suffix (rollback): a failed rollback never overwrites the failed config's tails
  local s=${1:+-$1}
  { dk logs --tail 2000 flashnext 2>&1 || cat "$OUT/rank1$s.log" 2>/dev/null; } | grep -av "NCCL INFO" | tail -80 > "$OUT/rank1-tail$s.txt"
  head_sh "grep -av 'NCCL INFO' $(printf %q "$MINE/rank0-${OUT##*/}$s.log") | tail -80" < /dev/null > "$OUT/rank0-tail$s.txt" 2>&1 || true
}

rollback() {  # 0 baseline verified | 3 baseline up, args not verified | 4 ROLLBACK FAILED
  PHASE=rollback
  log "ROLLBACK to the reference baseline"
  if stop_both && start_both "$BASE" rollback && wait_healthy; then
    curl -s -m 20 "$URL/get_server_info" > "$OUT/rollback-server-info.json"
    local v rc
    v=$(python3 - "$OUT/rollback-server-info.json" 2>&1 <<'EOF'
import json, sys
want = {"max_running_requests": 6, "chunked_prefill_size": 4096, "speculative_num_steps": 3, "disable_radix_cache": True,
        "mem_fraction_static": 0.8, "sampling_backend": "pytorch", "page_size": 64}
try:
    d = json.load(open(sys.argv[1]))
    bad = {k: d.get(k) for k, v in want.items() if d.get(k) != v}
except Exception as e:
    print(f"ROLLBACK UNVERIFIED: get_server_info unreadable ({type(e).__name__}: {e})"); sys.exit(3)
print("rollback verified: baseline args" if not bad else f"ROLLBACK ARGS DIFFER: {bad}")
sys.exit(3 if bad else 0)
EOF
    ); rc=$?
    log "$v"; return $(( rc == 0 ? 0 : 3 ))
  else
    keep_tails rollback; log "ROLLBACK FAILED: server down or in an unknown state; tails in $OUT"; return 4
  fi
}

if [[ "${1:-}" == "rollback" ]]; then
  OUT=$RES/rollback-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$OUT" || exit 1
  trap on_signal TERM INT
  bash -n "$BASE/serve-rank0.sh" && bash -n "$BASE/serve-rank1.sh" \
    || { log "PREFLIGHT: $BASE lacks parseable serve scripts; nothing stopped"; exit 1; }
  rollback; exit $?
fi
NAME=${1:?NAME}; CFG=${2:?CFG_DIR}; PLAN=${3:-}
OUT=$RES/$NAME; mkdir -p "$OUT" || exit 1; cp "$CFG"/serve-rank*.sh "$CFG"/diff.json "$OUT/" 2>/dev/null || true
trap on_signal TERM INT
log "restart window open: $NAME ($(cat "$CFG/diff.json" 2>/dev/null | tr -d '\n '))"
preflight "$CFG" || { log "nothing stopped: the server keeps its current config"; exit 1; }
PHASE=boot
if ! stop_both; then
  log "RESTART ABORTED: the stop was not confirmed"
elif ! start_both "$CFG" || ! wait_healthy; then
  log "BOOT FAILED: $NAME"
else
  PHASE=up
  dk logs flashnext 2>&1 | grep -v "NCCL INFO" > "$OUT/rank1-boot.txt" || true
  mrc=0
  timeout -k 30 "$MEASURE_TIMEOUT_S" "$MINE/fx.sh" measure "$NAME" "$PLAN" >> "$OUT/restart.log" 2>&1 9>&- || { mrc=5; log "measure failed (see fx.log)"; }
  if alive; then log "config $NAME up$( ((mrc)) && echo ', measure FAILED' || echo ' and measured'); server stays on it until the next restart or rollback"; exit $mrc; fi
  PHASE=boot; log "SERVER DOWN after the measure of $NAME"
fi
keep_tails; rollback; rc=$?; exit $(( rc == 0 ? 2 : rc ))
