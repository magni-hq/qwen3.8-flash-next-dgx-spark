#!/usr/bin/env bash
# v_all.sh: every correctness arm on the Vast box, one after another, detached from any laptop session.
# Each arm: boot (or record the boot failure), GSM8K-100, real-text acceptance (c=1, 16+16 prompts), stop.
# One line per arm goes to /root/runs/SUMMARY.txt as it finishes.
set -uo pipefail
K=/root/kit
S=/root/runs/SUMMARY.txt
FP8_PATTERN='(self_attn|linear_attn|shared_expert)'

arm() {  # arm NAME [ENV=VAL ...] -- [sglang args...]
  local name=$1
  echo "=== $(date -u +%H:%M:%SZ) $name" | tee -a "$S"
  bash "$K/v_run.sh" "$@" > "/root/runs/$name.out" 2>&1
  local rc=$?
  { echo "rc=$rc"; cat "/root/runs/$name/result.txt" 2>/dev/null | head -8; } | tee -a "$S"
  bash "$K/vserve.sh" stop > /dev/null 2>&1 || true
}

hot_map() {  # build the draft hot-token list from V0's own replies
  python3 - <<'EOF'
import json
rows = json.load(open("/root/runs/V0-base/accept-c1.json"))["requests"]
with open("/root/runs/v0-replies.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps({"text": r["text"]}) + "\n")
EOF
  python3 "$K/make_token_map.py" "$K/prompts-real.json" /root/runs/v0-replies.jsonl 32768 "$K/hot32k.pt" | tee -a "$S"
}

arm V0-base --
arm V1-fp8dense "FLASHNEXT_FP8_DENSE=$FP8_PATTERN" --
arm V3-mrr64 -- --max-running-requests 64 --cuda-graph-max-bs 64
arm V5-radix VSERVE_DROP=--disable-radix-cache --
arm V4-mixedchunk -- --enable-mixed-chunk
arm V8-spec45 -- --speculative-num-steps 4 --speculative-num-draft-tokens 5
arm V9-spec56 -- --speculative-num-steps 5 --speculative-num-draft-tokens 6
arm V7-fp8kv -- --kv-cache-dtype fp8_e4m3
arm V6-pp2 -- --tp-size 1 --pp-size 2
hot_map && arm V2-tokmap-naive -- --speculative-token-map "$K/hot32k.pt"
echo "=== $(date -u +%H:%M:%SZ) ALL DONE" | tee -a "$S"
