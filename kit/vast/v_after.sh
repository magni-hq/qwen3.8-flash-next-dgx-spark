#!/usr/bin/env bash
# queued after v_all.sh: FP8-dense prefill/decode A/B on this box (relative only)
set -uo pipefail
while pgrep -f "^bash /root/kit/v_all.sh" > /dev/null; do sleep 20; done
P="800:1:4,6000:1:3,12000:1:2,800:6:18"
for i in 1 2; do
  bash /root/kit/v_bench.sh V10-ab-base-$i "$P" -- > /root/runs/V10-ab-base-$i.out 2>&1
  bash /root/kit/v_bench.sh V11-ab-fp8-$i "$P" "FLASHNEXT_FP8_DENSE=(self_attn|linear_attn|shared_expert)" -- > /root/runs/V11-ab-fp8-$i.out 2>&1
done
echo "AB DONE $(date -u +%H:%M:%SZ)" >> /root/runs/SUMMARY.txt
