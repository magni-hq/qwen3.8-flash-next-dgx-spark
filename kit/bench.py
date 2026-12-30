"""Streaming completion load client for fx.sh. Requires server token accounting."""
import argparse
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from time import perf_counter

from accept import MODEL, post

WORDS = "river cloud seed day sun window road sky city plant light paper leaf map dog green cold morning blue book".split()


def request(url, prompt, count):
    body = dict(model=MODEL, prompt=prompt, max_tokens=count, temperature=0,
                ignore_eos=True, stream=True, stream_options={"include_usage": True})
    start = perf_counter()
    first = usage = None
    with post(url.rstrip("/") + "/v1/completions", body) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            if first is None and any(c.get("text") for c in event["choices"]):
                first = perf_counter()
        else:
            raise ValueError("Incomplete stream")
    if first is None or not usage or usage["completion_tokens"] != count:
        raise ValueError("Missing first token, missing usage or short response")
    return usage["prompt_tokens"], first - start, (perf_counter() - first) / (count - 1)


def cell(url, spec, count):
    words, concurrency, n = map(int, spec.split(":"))
    if min(words, concurrency, n) < 1 or count < 2 or concurrency > n:
        raise ValueError(spec)
    rng = random.Random(spec)
    prompts = [" ".join(rng.choices(WORDS, k=words)) for _ in range(n)]
    with ThreadPoolExecutor(concurrency) as pool:
        start = perf_counter()
        tokens, ttft, tpot = zip(*pool.map(lambda p: request(url, p, count), prompts))
        wall = perf_counter() - start
    return dict(in_words=words, in_tokens_mean=mean(tokens), out_len=count,
                concurrency=concurrency, requests=n, wall_s=wall, output_tok_s=n*count/wall,
                req_s=n/wall, ttft_mean=mean(ttft), ttft_p99=sorted(ttft)[math.ceil(.99*n)-1],
                tpot_mean=mean(tpot))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("url", "plan", "json"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--out", type=int, default=256)
    args = parser.parse_args()
    rows = [cell(args.url, spec, args.out) for spec in args.plan.split(",")]
    with open(args.json, "w") as f:
        json.dump(dict(model=MODEL, out_len=args.out, rows=rows), f, indent=2)
    print(json.dumps(rows))
