#!/usr/bin/env python3
"""One table row per run, in the brief's shape: out tok/s by concurrency (1k prompts), TTFT mean/p99 at
1k/7k/14k input, TPOT at c=1, GSM8K-100 and real-text acceptance.

Usage: summarize.py RESULTS_DIR RUN [RUN ...]   (reads RUN/bench.json, quality.json, accept-c1.json)
"""
import json
import os
import sys


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def row(results, run):
    d = os.path.join(results, run)
    bench, qual, acc = load(f"{d}/bench.json"), load(f"{d}/quality.json"), load(f"{d}/accept-c1.json")
    out = {"run": run}
    if bench:
        for r in bench["rows"]:
            size = round(r["in_tokens_mean"] / 1000)
            if r["in_words"] == 800:
                out[f"tok/s c{r['concurrency']}"] = round(r["output_tok_s"], 1)
            if r["concurrency"] == 1 or r["in_words"] == 800 and r["concurrency"] == 6:
                tag = f"{size}k c{r['concurrency']}"
                out[f"TTFT {tag}"] = f"{r['ttft_mean'] * 1000:.0f}/{r['ttft_p99'] * 1000:.0f}"
            if r["in_words"] == 800 and r["concurrency"] == 1:
                out["TPOT c1 ms"] = round(r["tpot_mean"] * 1000, 1)
    if qual:
        out["GSM8K"] = round(qual["acc"] * 100)
    if acc:
        for s in acc["sets"]:
            out[f"accept {s['set']}"] = round(s["accept_length"], 2) if s["accept_length"] else None
            out[f"TPOT {s['set']} ms"] = round(s["tpot_mean"] * 1000, 1) if s["tpot_mean"] else None
    return out


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    rows = [row(sys.argv[1], r) for r in sys.argv[2:]]
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")


if __name__ == "__main__":
    main()
