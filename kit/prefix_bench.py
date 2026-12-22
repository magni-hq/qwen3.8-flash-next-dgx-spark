#!/usr/bin/env python3
"""Shared-prefix TTFT bench (stdlib only): what the radix cache buys on agent/chat-like traffic.

Every request = one shared prefix (a long system prompt, random words, fixed seed) + a unique suffix. The cache
is flushed first; one warm request seeds the prefix; then N requests at concurrency C stream /generate. Reports
TTFT and the server's own cached_tokens per request (meta_info), so a hit is proven, not inferred.

Usage: prefix_bench.py --url URL --json OUT [--prefix-words 4000] [--suffix-words 120] [--n 24] [--conc 4] [--out 64]
"""
import argparse
import json
import random
import statistics
import threading
import time
import urllib.request

WORDS = ("alpha river stone cloud market engine signal garden window paper copper orbit lattice harbor velvet "
         "quartz meadow cipher summit falcon ember tundra prism canyon beacon mosaic nectar vortex willow zenith").split()


def post(url, body, timeout=900):
    return urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(),
                                                         {"Content-Type": "application/json"}), timeout=timeout)


def one(url, text, out_len):
    t0 = time.perf_counter()
    first, meta = None, None
    body = {"text": text, "stream": True, "sampling_params": {"temperature": 0, "max_new_tokens": out_len,
                                                               "ignore_eos": True}}
    with post(url + "/generate", body) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:].strip())
            if first is None and ev.get("text"):
                first = time.perf_counter()
            meta = ev.get("meta_info") or meta
    return {"ttft": first - t0, "e2e": time.perf_counter() - t0, "prompt_tokens": meta["prompt_tokens"],
            "cached_tokens": meta.get("cached_tokens", 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="rank-0 server, e.g. http://RANK0_HOST:30000")
    ap.add_argument("--json", required=True)
    ap.add_argument("--prefix-words", type=int, default=4000)
    ap.add_argument("--suffix-words", type=int, default=120)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--out", type=int, default=64)
    a = ap.parse_args()
    rng = random.Random(7)
    prefix = " ".join(rng.choice(WORDS) for _ in range(a.prefix_words))
    texts = [prefix + "\n" + " ".join(rng.choice(WORDS) for _ in range(a.suffix_words)) for _ in range(a.n + 1)]
    flushed = post(a.url + "/flush_cache", {}).read().decode()[:80]
    warm = one(a.url, texts[0], 8)
    res, lock, idx = [], threading.Lock(), [1]

    def worker():
        while True:
            with lock:
                if idx[0] > a.n:
                    return
                i = idx[0]
                idx[0] += 1
            r = one(a.url, texts[i], a.out)
            with lock:
                res.append(r)

    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker) for _ in range(a.conc)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    wall = time.perf_counter() - t0
    tt = sorted(r["ttft"] for r in res)
    summary = {"flush": flushed, "warm": warm, "n": len(res), "conc": a.conc, "wall_s": wall,
               "prompt_tokens_mean": statistics.mean(r["prompt_tokens"] for r in res),
               "cached_share": sum(r["cached_tokens"] for r in res) / sum(r["prompt_tokens"] for r in res),
               "ttft_mean": statistics.mean(tt), "ttft_p50": tt[len(tt) // 2], "ttft_p99": tt[min(len(tt) - 1, int(.99 * len(tt)))]}
    json.dump({"summary": summary, "requests": res}, open(a.json, "w"), indent=1)
    print(f"shared-prefix n={len(res)} c={a.conc}: prompt {summary['prompt_tokens_mean']:.0f} tok, cached "
          f"{summary['cached_share']:.1%}, TTFT mean {summary['ttft_mean'] * 1000:.0f} ms p50 "
          f"{summary['ttft_p50'] * 1000:.0f} p99 {summary['ttft_p99'] * 1000:.0f} (warm-up TTFT {warm['ttft'] * 1000:.0f} ms)")


if __name__ == "__main__":
    main()
