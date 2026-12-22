#!/usr/bin/env python3
"""Build a draft hot-token list for --speculative-token-map (FR-Spec style) from real text.

Counts token frequencies over the real-text prompts plus the model's own replies to them (the replies are what
the drafter must predict), tops up with the lowest ids (BPE merge order is a frequency proxy) to N, and always
keeps special tokens. Writes a torch list file SGLang's load_token_map reads, plus coverage stats: the share of
reply tokens inside the set, an upper bound on draftable positions.

Usage: make_token_map.py PROMPTS_JSON REPLIES_JSONL N OUT.pt     (REPLIES_JSONL: one {"text": ...} per line)
"""
import collections
import json
import sys

import torch
from transformers import AutoTokenizer

MODEL = "RadixArk/Qwen3.8-Flash-Next-NVFP4"


def main(prompts_path, replies_path, n, out):
    n = int(n)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    counts = collections.Counter()
    for row in json.load(open(prompts_path)):
        counts.update(tok.encode(row["text"], add_special_tokens=False))
    reply_ids = []
    for line in open(replies_path):
        ids = tok.encode(json.loads(line)["text"], add_special_tokens=False)
        reply_ids += ids
        counts.update(ids)
    hot = [t for t, _ in counts.most_common(n)]
    special = set(tok.all_special_ids)
    hot_set = set(hot) | special
    next_id = 0
    while len(hot_set) < n:
        hot_set.add(next_id)
        next_id += 1
    hot = sorted(hot_set)
    torch.save(hot, out)
    covered = sum(t in hot_set for t in reply_ids) / max(len(reply_ids), 1)
    print(f"hot tokens {len(hot)} (from text {min(n, len(counts))}, special {len(special)}); "
          f"reply-token coverage {covered:.4f} over {len(reply_ids)} tokens -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
