#!/usr/bin/env python3
"""Sample the server's own scheduler counters while a bench cell runs (stdlib only).

Writes one CSV row per sample: wall time, running, waiting, used tokens, gen throughput, accept length.
Answers questions like "does the scheduler admit as many requests as max_running_requests says?".

Usage: loadwatch.py URL OUT_CSV SECONDS [INTERVAL_S]
"""
import json
import sys
import time
import urllib.request


def main(url, out, seconds, interval="0.25"):
    end = time.time() + float(seconds)
    with open(out, "w") as f:
        f.write("t,running,waiting,used_tokens,gen_tok_s,accept_length\n")
        while time.time() < end:
            try:
                l = json.load(urllib.request.urlopen(url + "/v1/loads", timeout=5))["loads"][0]
                f.write(f"{time.time():.3f},{l['num_running_reqs']},{l['num_waiting_reqs']},{l['num_used_tokens']},"
                        f"{l['gen_throughput']:.1f},{(l.get('speculative') or {}).get('accept_length', '')}\n")
                f.flush()
            except Exception as e:  # a missed sample is logged, never fatal
                f.write(f"{time.time():.3f},,,,,error {e}\n")
            time.sleep(float(interval))


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    main(*sys.argv[1:])
