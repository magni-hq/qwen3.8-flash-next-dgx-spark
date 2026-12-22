#!/usr/bin/env bash
# queued last: a torch-profiler trace of the base config at c=1 on real chat text (where a decode round goes)
set -uo pipefail
while pgrep -f "^bash /root/kit/v_(all|after|after2|after3)\.sh" > /dev/null; do sleep 20; done
S=/root/runs/SUMMARY.txt; N=V18-profile; O=/root/runs/$N
echo "=== $(date -u +%H:%M:%SZ) $N" >> $S
if bash /root/kit/vserve.sh start $N > /root/runs/$N.boot 2>&1; then
  python3 /root/kit/accept.py --url http://127.0.0.1:30000 --prompts /root/kit/prompts-real.json --sets sharegpt --n 2 --json $O/warm.json > /dev/null 2>&1
  mkdir -p $O/trace
  curl -s -m 30 -X POST http://127.0.0.1:30000/start_profile -H "Content-Type: application/json" \
    -d "{\"output_dir\": \"$O/trace\", \"num_steps\": 40, \"activities\": [\"CPU\", \"GPU\"]}" >> $S
  python3 /root/kit/accept.py --url http://127.0.0.1:30000 --prompts /root/kit/prompts-real.json --sets sharegpt --n 1 --json $O/profiled.json >> $S 2>&1
  for i in $(seq 60); do ls $O/trace/*.json* >/dev/null 2>&1 && break; sleep 5; done; sleep 15
  ls -la $O/trace >> $S
else echo "BOOT FAILED" >> $S; fi
bash /root/kit/vserve.sh stop > /dev/null 2>&1 || true
echo "AFTER4 DONE $(date -u +%H:%M:%SZ)" >> $S
