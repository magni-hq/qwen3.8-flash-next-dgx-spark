#!/usr/bin/env python3
"""Overlay flashnext-tp-hot-head: make --speculative-token-map correct under tensor parallelism.

Stock SGLang (eagle_worker_v2.init_lm_head) slices the draft head as head.data[hot_token_id], but under TP the
target head is vocab-parallel: rank r holds rows [r*V/tp, (r+1)*V/tp). Rank 0 picks the right rows only for
ids below V/tp and every other rank picks wrong tokens, and the gathered draft logits are 2*H wide while
hot_token_id has H entries: a device-side assert at TP2 (measured on the Vast box, arm V2-tokmap-naive).

Fix: under TP, gather the full head once at init, take the hot rows into a replicated [H, hidden] head on every
rank, and turn off the draft logits processor's TP gather (its vocab is now H). Each rank computes identical hot
logits locally, which also drops one logits all-gather per draft step. TP=1 keeps the stock path.

Usage: patch_tp_hot_head.py ORIGINAL_eagle_worker_v2.py PATCHED_OUT.py   (refuses unless the anchor is unique)
"""
import sys

ANCHOR = """            if self.hot_token_id is not None and head is not None:
                head = head.clone()
                self.hot_token_id = self.hot_token_id.to(head.device)
                head.data = head.data[self.hot_token_id]"""

REPLACEMENT = """            if self.hot_token_id is not None and head is not None:
                head, self.hot_token_id = _flashnext_hot_head(
                    head, self.hot_token_id, self.draft_runner.model
                )"""

HELPER = '''

# ---- overlay flashnext-tp-hot-head (see kit/overlays/) ----
def _flashnext_hot_head(head, hot_token_id, draft_model):
    """Hot-vocab draft head that is correct under TP: replicated rows, no logits gather."""
    import logging as _logging

    from sglang.srt.distributed import (
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
    )

    log = _logging.getLogger("flashnext-tp-hot-head")
    hot = hot_token_id.to(head.device)
    tp = get_tensor_model_parallel_world_size()
    if tp == 1:
        new = head.clone()
        new.data = head.data[hot]
        return new, hot
    full = tensor_model_parallel_all_gather(head.data.contiguous(), dim=0)  # row i = token i (padding at the end)
    if int(hot.max()) >= full.shape[0]:
        raise ValueError(f"hot token id {int(hot.max())} beyond the gathered vocab {full.shape[0]}")
    new = head.clone()
    new.data = full[hot].contiguous()
    del full
    lp = draft_model.logits_processor
    lp.do_tensor_parallel_all_gather = False
    lp.do_tensor_parallel_all_gather_dp_attn = False
    lp.vocab_size = hot.numel()
    log.warning("[flashnext-tp-hot-head] installed: tp=%d, replicated draft head %s from %d hot ids",
                tp, tuple(new.shape), hot.numel())
    return new, hot
'''


def main(src, dst):
    text = open(src).read()
    if text.count(ANCHOR) != 1 or "_flashnext_hot_head" in text:
        sys.stderr.write(f"anchor count {text.count(ANCHOR)} or already patched in {src}; refusing\n")
        sys.exit(2)
    open(dst, "w").write(text.replace(ANCHOR, REPLACEMENT) + HELPER)
    print(f"patched {src} -> {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
