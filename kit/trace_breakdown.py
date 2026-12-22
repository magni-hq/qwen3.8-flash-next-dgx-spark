#!/usr/bin/env python3
"""Where a decode round's time goes, from one rank's torch-profiler trace (Chrome JSON, .json or .json.gz).

Groups GPU kernels into families by name, sums their time, measures GPU busy (the union of kernel intervals)
against the traced wall span, and lists the top kernels. Families are name heuristics; the top list shows the
raw names so a misfiled kernel is visible.

Usage: trace_breakdown.py TRACE [--top 25]
"""
import argparse
import collections
import gzip
import json
import re

FAMILIES = [  # first match wins
    ("comm (NCCL/custom AR)", r"nccl|allreduce|all_reduce|cross_device|AllGather|ReduceScatter|lamport"),
    ("MoE experts (FP4)", r"moe|expert|fp4|nvfp4|Sm1[02]0.*Fp4|cutlass.*[Ee]4m3.*[Ee]2m1|shuffle_rows|permute"),
    ("GEMM BF16/FP8 (dense linears)", r"gemm|nvjet|cublas|sm\d+_xmma|cutlass|matmul|scaled_mm|fp8"),
    ("attention (full + indexer)", r"flashinfer|BatchPrefill|BatchDecode|attention|attn|mha|fmha|indexer|qsa|topk"),
    ("GDN / linear attention", r"gated_delta|delta_rule|fused_recurrent|chunk_|conv1d|replay|ssm|mamba|recurrent"),
    ("norm / rope / activation", r"norm|rope|rotary|silu|swiglu|act_and_mul|gelu|softplus|sigmoid"),
    ("sampling / logits", r"argmax|softmax|sample|top_k|topk|logit|gumbel|multinomial"),
    ("copies / indexing", r"copy|Memcpy|Memset|gather|scatter|index|cat|fill|elementwise|vectorized|unrolled|reduce"),
]


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return json.load(f)


def family(name):
    for fam, pat in FAMILIES:
        if re.search(pat, name, re.I):
            return fam
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    events = load(a.trace).get("traceEvents", [])
    kernels = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not kernels:
        raise SystemExit("no GPU kernel events in the trace (was GPU activity recorded?)")
    kernels.sort(key=lambda e: e["ts"])
    start, end = kernels[0]["ts"], max(e["ts"] + e["dur"] for e in kernels)
    busy, cur_s, cur_e = 0.0, None, None
    for e in kernels:  # union of intervals = GPU busy time
        s, t = e["ts"], e["ts"] + e["dur"]
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, t
        else:
            cur_e = max(cur_e, t)
    busy += cur_e - cur_s
    span = end - start
    fam_t, fam_n, by_name = collections.Counter(), collections.Counter(), collections.Counter()
    for e in kernels:
        f = family(e["name"])
        fam_t[f] += e["dur"]
        fam_n[f] += 1
        by_name[e["name"][:110]] += e["dur"]
    total = sum(fam_t.values())
    print(f"span {span / 1e3:.1f} ms, GPU busy {busy / 1e3:.1f} ms ({busy / span:.1%}), idle {(span - busy) / 1e3:.1f} ms; "
          f"{len(kernels)} kernels, kernel-time sum {total / 1e3:.1f} ms")
    for f, t in fam_t.most_common():
        print(f"  {f:34s} {t / 1e3:9.1f} ms  {t / total:6.1%}  {fam_n[f]:6d} kernels  {t / fam_n[f]:7.1f} us avg")
    print("top kernels:")
    for n, t in by_name.most_common(a.top):
        print(f"  {t / 1e3:8.1f} ms  {family(n)[:16]:16s}  {n}")


if __name__ == "__main__":
    main()
