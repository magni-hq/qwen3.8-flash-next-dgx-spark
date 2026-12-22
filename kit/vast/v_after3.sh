#!/usr/bin/env bash
# queued after v_after2: the TP-correct token map (overlay flashnext-tp-hot-head) with data-free hot sets
set -uo pipefail
while pgrep -f "^bash /root/kit/v_(all|after|after2)\.sh" > /dev/null; do sleep 20; done
S=/root/runs/SUMMARY.txt
for spec in "V16-tokmap32k-fixed /root/kit/hot32k-A-lowest-ids.pt" "V17-tokmap64k-fixed /root/kit/hot64k-A-lowest-ids.pt"; do
  set -- $spec
  echo "=== $(date -u +%H:%M:%SZ) $1" >> $S
  bash /root/kit/v_run.sh $1 -- --speculative-token-map $2 > /root/runs/$1.out 2>&1; echo "rc=$?" >> $S
  cat /root/runs/$1/result.txt >> $S 2>/dev/null; grep -h "flashnext-tp-hot-head" /root/runs/$1/server.log | head -2 >> $S
  bash /root/kit/vserve.sh stop > /dev/null 2>&1 || true
done
echo "AFTER3 DONE $(date -u +%H:%M:%SZ)" >> $S
