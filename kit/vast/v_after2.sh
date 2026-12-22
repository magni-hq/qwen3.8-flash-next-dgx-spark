#!/usr/bin/env bash
# queued after the FP8 A/B: spec shapes inside the QSA cap (draft tokens <= 4), then radix on a shared prefix
set -uo pipefail
while pgrep -f "^bash /root/kit/v_(all|after)\.sh" > /dev/null; do sleep 20; done
S=/root/runs/SUMMARY.txt
for spec in "V14-topk2 -- --speculative-eagle-topk 2" "V15-spec23 -- --speculative-num-steps 2 --speculative-num-draft-tokens 3"; do
  set -- $spec; name=$1; shift
  echo "=== $(date -u +%H:%M:%SZ) $name" >> $S
  bash /root/kit/v_run.sh $name "$@" > /root/runs/$name.out 2>&1; echo "rc=$?" >> $S; cat /root/runs/$name/result.txt >> $S 2>/dev/null
  bash /root/kit/vserve.sh stop > /dev/null 2>&1 || true
done
for arm in "V12-prefix-base" "V13-prefix-radix"; do
  echo "=== $(date -u +%H:%M:%SZ) $arm" >> $S
  if [ $arm = V13-prefix-radix ]; then export VSERVE_DROP=--disable-radix-cache; else unset VSERVE_DROP; fi
  if bash /root/kit/vserve.sh start $arm > /root/runs/$arm.boot 2>&1; then
    python3 /root/kit/prefix_bench.py --url http://127.0.0.1:30000 --json /root/runs/$arm/prefix.json --n 24 --conc 4 >> $S 2>&1
  else echo "BOOT FAILED" >> $S; fi
  bash /root/kit/vserve.sh stop > /dev/null 2>&1 || true
done
echo "AFTER2 DONE $(date -u +%H:%M:%SZ)" >> $S
