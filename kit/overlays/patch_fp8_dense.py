#!/usr/bin/env python3
"""Overlay flashnext-fp8-dense: online FP8 for the BF16 linears the NVFP4 checkpoint left unquantized.

RadixArk/Qwen3.8-Flash-Next-NVFP4 quantizes only the routed experts. Attention, GDN projections and the shared
expert stay BF16: ~7.2 GB of the ~13 GB a TP2 decode round reads. SGLang's ModelOpt config routes every
excluded linear to UnquantizedLinearMethod; this overlay routes the ones matching FLASHNEXT_FP8_DENSE (a regex
on the module prefix) to SGLang's own online Fp8LinearMethod instead (per-channel weights quantized at load,
per-token dynamic activations), the scheme Qwen's FP8 checkpoints use for these same projections.
Router gates, hyper-connections, PLE, vision and lm_head always stay BF16.

Inert unless FLASHNEXT_FP8_DENSE is set. Each process logs one "installed" line with its pattern and, after
loading, how many layers it converted (`[flashnext-fp8-dense]` lines in the server log).

Usage: patch_fp8_dense.py ORIGINAL_modelopt_quant.py PATCHED_OUT.py
Refuses (exit 2) unless the anchor appears exactly once, so a changed image never gets a silent patch.
"""
import sys

ANCHOR = """            if is_layer_skipped(
                prefix, self.exclude_modules, self.packed_modules_mapping
            ) or self.is_layer_excluded(prefix):
                return UnquantizedLinearMethod()
            return Linear(self)"""

REPLACEMENT = """            if is_layer_skipped(
                prefix, self.exclude_modules, self.packed_modules_mapping
            ) or self.is_layer_excluded(prefix):
                return _flashnext_fp8_dense(layer, prefix) or UnquantizedLinearMethod()
            return Linear(self)"""

HELPER = '''

# ---- overlay flashnext-fp8-dense (see kit/overlays/) ----
import logging as _fn_logging
import os as _fn_os
import re as _fn_re

_FN_LOG = _fn_logging.getLogger("flashnext-fp8-dense")
_FN_PATTERN = _fn_os.environ.get("FLASHNEXT_FP8_DENSE", "")
_FN_NEVER = _fn_re.compile(r"(\\.gate$|\\.mlp\\.gate\\b|shared_expert_gate|hyper_connection|\\.ple\\b|visual|lm_head)")
_FN_STATE = {"installed": False, "converted": 0}


def _flashnext_fp8_dense(layer, prefix):
    """Return an online FP8 linear method for an excluded BF16 linear matching FLASHNEXT_FP8_DENSE, else None."""
    if not _FN_PATTERN:
        return None
    from sglang.srt.layers.linear import LinearBase

    if not _FN_STATE["installed"]:
        _FN_STATE["installed"] = True
        _FN_LOG.warning("[flashnext-fp8-dense] installed: pattern=%r", _FN_PATTERN)
    if not isinstance(layer, LinearBase) or _FN_NEVER.search(prefix) or not _fn_re.search(_FN_PATTERN, prefix):
        return None
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

    _FN_STATE["converted"] += 1
    n = _FN_STATE["converted"]
    if n <= 3 or n % 25 == 0:
        _FN_LOG.warning("[flashnext-fp8-dense] FP8 online #%d: %s", n, prefix)
    return Fp8LinearMethod(Fp8Config(is_checkpoint_fp8_serialized=False, activation_scheme="dynamic"))
'''


def main(src, dst):
    text = open(src).read()
    count = text.count(ANCHOR)
    if count != 1:
        sys.stderr.write(f"anchor found {count} times in {src}; refusing to patch\n")
        sys.exit(2)
    if "_flashnext_fp8_dense" in text:
        sys.stderr.write(f"{src} is already patched\n")
        sys.exit(2)
    open(dst, "w").write(text.replace(ANCHOR, REPLACEMENT) + HELPER)
    print(f"patched {src} -> {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
