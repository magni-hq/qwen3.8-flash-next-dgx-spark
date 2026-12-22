#!/usr/bin/env python3
"""Real-text speculative acceptance and per-stream speed on a live SGLang server (stdlib only).

Streams /generate (temperature 0) for pre-rendered chat prompts and reads the server's own per-request
spec counters from the final chunk's meta_info: verify rounds, accepted drafts and the histogram of
accepted drafts per round. Random-word prompts loop and inflate acceptance; this measures real text.

Before trusting the rendering it sends prompt 0 through /v1/chat/completions and requires the same
prompt_tokens as /generate reports for the rendered text (exit 3 on a mismatch).

Usage: accept.py --url URL --prompts prompts-real.json --json OUT [--sets gsm8k,sharegpt] [--n 16]
                 [--conc 1] [--max-new 256]
"""
import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request

MODEL = "RadixArk/Qwen3.8-Flash-Next-NVFP4"


def post(url, body, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def check_rendering(url, row):
    chat = json.load(post(url + "/v1/chat/completions", {
        "model": MODEL, "messages": row["messages"], "max_tokens": 1, "temperature": 0}))
    gen = json.load(post(url + "/generate", {"text": row["text"],
                                               "sampling_params": {"temperature": 0, "max_new_tokens": 1}}))
    a, b = chat["usage"]["prompt_tokens"], gen["meta_info"]["prompt_tokens"]
    print(f"[check] rendering of {row['id']}: chat endpoint {a} prompt tokens, rendered text {b}", flush=True)
    return a == b


def one(url, row, max_new):
    body = {"text": row["text"], "stream": True,
            "sampling_params": {"temperature": 0, "max_new_tokens": max_new}}
    t0 = time.perf_counter()
    first = None
    meta = None
    text = ""
    with post(url + "/generate", body) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if first is None and ev.get("text"):
                first = time.perf_counter()
            text = ev.get("text") or text  # SGLang streams the cumulative text (incremental_streaming_output off)
            meta = ev.get("meta_info") or meta
    t1 = time.perf_counter()
    if meta is None or first is None:
        raise RuntimeError(f"{row['id']}: stream ended without text or meta_info")
    n = meta["completion_tokens"]
    return {"id": row["id"], "set": row["set"], "prompt_tokens": meta["prompt_tokens"], "completion_tokens": n,
            "ttft": first - t0, "e2e": t1 - t0, "tpot": (t1 - first) / max(n - 1, 1),
            "verify_ct": meta.get("spec_verify_ct", 0), "accept_length": meta.get("spec_accept_length"),
            "hist": meta.get("spec_accept_histogram"), "finish": (meta.get("finish_reason") or {}).get("type"),
            "text": text}


def run_set(url, rows, conc, max_new):
    out, lock, idx, errors = [], threading.Lock(), [0], []

    def worker():
        while True:
            with lock:
                if idx[0] >= len(rows):
                    return
                i = idx[0]
                idx[0] += 1
            try:
                r = one(url, rows[i], max_new)
            except Exception as e:  # keep going, but count and report every failure
                with lock:
                    errors.append(f"{rows[i]['id']}: {e}")
                continue
            with lock:
                out.append(r)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(conc)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return out, errors, time.perf_counter() - t0


def summarize(name, res, errors, wall, conc):
    tokens = sum(r["completion_tokens"] for r in res)
    rounds = sum(r["verify_ct"] for r in res)
    hist = [0] * max((len(r["hist"]) for r in res if r["hist"]), default=0)
    for r in res:
        for k, v in enumerate(r["hist"] or []):
            hist[k] += v
    total = sum(hist) or 1
    # P(round accepts >= k drafts): the chance the k-th draft position lands, given a round
    reach = [sum(hist[k:]) / total for k in range(1, len(hist))]
    return {"set": name, "conc": conc, "requests": len(res), "errors": errors, "wall_s": wall,
            "output_tokens": tokens, "verify_rounds": rounds,
            "accept_length": tokens / rounds if rounds else None,
            "hist_rounds_by_accepted_drafts": hist, "p_accept_ge_k": reach,
            "tpot_mean": statistics.mean(r["tpot"] for r in res) if res else None,
            "ttft_mean": statistics.mean(r["ttft"] for r in res) if res else None,
            "per_stream_tok_s": statistics.mean(1 / r["tpot"] for r in res) if res else None,
            "output_tok_s": tokens / wall if wall else None,
            "mean_completion_tokens": tokens / len(res) if res else None,
            "finish_length_share": sum(r["finish"] == "length" for r in res) / len(res) if res else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="rank-0 server, e.g. http://RANK0_HOST:30000")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--sets", default="gsm8k,sharegpt")
    ap.add_argument("--n", type=int, default=16, help="prompts per set (first N)")
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args()
    rows = json.load(open(a.prompts))
    if not check_rendering(a.url, rows[0]):
        sys.exit("[check] rendered prompt differs from the server's chat rendering; fix render_prompts.py first")
    report = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "url": a.url, "max_new": a.max_new,
              "sets": [], "requests": []}
    for name in a.sets.split(","):
        subset = [r for r in rows if r["set"] == name][: a.n]
        res, errors, wall = run_set(a.url, subset, a.conc, a.max_new)
        s = summarize(name, res, errors, wall, a.conc)
        report["sets"].append(s)
        report["requests"] += res
        print(f"{name} c={a.conc} n={len(res)} err={len(errors)}: accept {s['accept_length']:.2f} tok/round, "
              f"P(>=k drafts) {[round(p, 3) for p in s['p_accept_ge_k']]}, TPOT {s['tpot_mean'] * 1000:.1f} ms "
              f"({s['per_stream_tok_s']:.1f} tok/s/stream), {s['output_tok_s']:.1f} out tok/s, "
              f"mean out {s['mean_completion_tokens']:.0f} tok", flush=True)
        for e in errors:
            print(f"  ERROR {e}", flush=True)
    json.dump(report, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
