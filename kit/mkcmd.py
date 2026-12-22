#!/usr/bin/env python3
"""Build the exact launch script of one flashnext config for each rank, from the reference launcher plus a diff.

The baseline is the reference server's rank-1 launcher (read 2026-11-23), held here as structured env and
args so a config states only what it changes. Self-check: with an empty diff the generated rank-1 script
must reproduce the reference docker command byte for byte, or nothing is written.

Environment: HEAD_ADDR (required) is rank 0's address on the RoCE link (--dist-init-addr); HF_CACHE is the
host's Hugging Face cache, mounted into the container (default ~/.cache/huggingface).

Usage:
  mkcmd.py OUTDIR [--env KEY=VAL ...] [--set FLAG=VALUE ...] [--flag FLAG ...] [--del FLAG ...]
    --env   add or replace a container env var        e.g. --env NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1
    --set   add or replace a valued server flag       e.g. --set max-running-requests=32
    --flag  add a bare server flag                    e.g. --flag enable-mixed-chunk
    --del   remove a server flag (with its value)     e.g. --del disable-cuda-graph-padding
    --mount bind a host file read-only (overlays)     e.g. --mount /tmp/flashnext/overlays/x.py:/sgl-workspace/.../x.py
Writes OUTDIR/serve-rank0.sh, OUTDIR/serve-rank1.sh and OUTDIR/diff.json.
"""
import argparse
import json
import os
import shlex
import sys

HF_CACHE = os.environ.get("HF_CACHE", os.path.expanduser("~/.cache/huggingface"))  # host cache, mounted
HEAD_ADDR = os.environ.get("HEAD_ADDR", "")  # rank 0 on the RoCE link; required, checked in main()
IMAGE = "lmsysorg/sglang:qwen38flashnext"

BASE_ENV = [
    ("HF_HUB_OFFLINE", "1"),
    ("NCCL_SOCKET_IFNAME", "enp1s0f1np1"), ("GLOO_SOCKET_IFNAME", "enp1s0f1np1"), ("TP_SOCKET_IFNAME", "enp1s0f1np1"),
    ("NCCL_IB_HCA", "rocep1s0f1"), ("NCCL_IB_GID_INDEX", "3"), ("NCCL_NET", "IB"), ("NCCL_IB_DISABLE", "0"),
    ("NCCL_IB_ROCE_VERSION_NUM", "2"),
    ("NCCL_NVLS_ENABLE", "0"), ("NCCL_CUMEM_ENABLE", "0"), ("NCCL_IGNORE_CPU_AFFINITY", "1"), ("NCCL_CROSS_NIC", "0"),
    ("NCCL_MIN_NCHANNELS", "4"), ("NCCL_MAX_NCHANNELS", "4"), ("NCCL_DEBUG", "INFO"), ("NCCL_DEBUG_SUBSYS", "INIT,NET"),
]

# (flag, value or None for a bare flag), in the reference launcher's order; {rank} and {head} are filled per rank
BASE_ARGS = [
    ("model-path", "RadixArk/Qwen3.8-Flash-Next-NVFP4"), ("trust-remote-code", None), ("tp-size", "2"),
    ("nnodes", "2"), ("node-rank", "{rank}"), ("dist-init-addr", "{head}:29511"),
    ("quantization", "modelopt_fp4"), ("fp4-gemm-backend", "flashinfer_cutlass"), ("page-size", "64"),
    ("mamba-scheduler-strategy", "extra_buffer"), ("mamba-track-interval", "64"),
    ("speculative-algorithm", "NEXTN"), ("speculative-num-steps", "3"), ("speculative-eagle-topk", "1"),
    ("speculative-num-draft-tokens", "4"),
    ("chunked-prefill-size", "4096"), ("max-running-requests", "6"), ("context-length", "262144"),
    ("max-total-tokens", "600000"), ("mem-fraction-static", "0.80"), ("ple-offload-embedding", None),
    ("cuda-graph-max-bs", "8"), ("disable-cuda-graph-padding", None), ("disable-radix-cache", None),
    ("sampling-backend", "pytorch"), ("enforce-disable-flashinfer-allreduce-fusion", None),
    ("enable-linear-replayssm-spec", None), ("default-chat-template-kwargs", '{"enable_thinking": false}'),
    ("tool-call-parser", "qwen3_coder"), ("reasoning-parser", "qwen3"), ("host", "0.0.0.0"), ("port", "30000"),
]

# the reference docker command for rank 1 (whitespace-normalized); {hf_cache} and {head} are filled at check time
REFERENCE_RANK1 = (
    "docker run --rm --name flashnext --gpus all --network host --ipc host --shm-size 32g "
    "--device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1:-1 "
    "-v {hf_cache}:/root/.cache/huggingface -e HF_HUB_OFFLINE=1 "
    "-e NCCL_SOCKET_IFNAME=enp1s0f1np1 -e GLOO_SOCKET_IFNAME=enp1s0f1np1 -e TP_SOCKET_IFNAME=enp1s0f1np1 "
    "-e NCCL_IB_HCA=rocep1s0f1 -e NCCL_IB_GID_INDEX=3 -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_ROCE_VERSION_NUM=2 "
    "-e NCCL_NVLS_ENABLE=0 -e NCCL_CUMEM_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_CROSS_NIC=0 "
    "-e NCCL_MIN_NCHANNELS=4 -e NCCL_MAX_NCHANNELS=4 -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,NET "
    "--entrypoint bash lmsysorg/sglang:qwen38flashnext -lc \"sglang serve --model-path RadixArk/Qwen3.8-Flash-Next-NVFP4 "
    "--trust-remote-code --tp-size 2 --nnodes 2 --node-rank 1 --dist-init-addr {head}:29511 "
    "--quantization modelopt_fp4 --fp4-gemm-backend flashinfer_cutlass --page-size 64 "
    "--mamba-scheduler-strategy extra_buffer --mamba-track-interval 64 "
    "--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 "
    "--chunked-prefill-size 4096 --max-running-requests 6 --context-length 262144 --max-total-tokens 600000 "
    "--mem-fraction-static 0.80 --ple-offload-embedding --cuda-graph-max-bs 8 --disable-cuda-graph-padding "
    "--disable-radix-cache --sampling-backend pytorch --enforce-disable-flashinfer-allreduce-fusion "
    "--enable-linear-replayssm-spec --default-chat-template-kwargs '{\\\"enable_thinking\\\": false}' "
    "--tool-call-parser qwen3_coder --reasoning-parser qwen3 --host 0.0.0.0 --port 30000\""
)


def apply_diff(env_set, arg_set, flags, dels):
    env = dict(BASE_ENV)
    order = [k for k, _ in BASE_ENV]
    for kv in env_set:
        k, v = kv.split("=", 1)
        if k not in env:
            order.append(k)
        env[k] = v
    args = list(BASE_ARGS)
    known = {f for f, _ in args}
    for d in dels:
        if d not in known:
            sys.exit(f"--del {d}: not a baseline flag")
        args = [(f, v) for f, v in args if f != d]
    for fv in arg_set:
        f, v = fv.split("=", 1)
        if any(a == f for a, _ in args):
            args = [(a, v if a == f else w) for a, w in args]
        else:
            args.append((f, v))
    for f in flags:
        if not any(a == f for a, _ in args):
            args.append((f, None))
    return [(k, env[k]) for k in order], args


def server_cmd(args, rank):
    parts = ["sglang serve"]
    for f, v in args:
        if v is None:
            parts.append(f"--{f}")
        elif f == "default-chat-template-kwargs":
            parts.append(f"--{f} '{v.replace(chr(34), chr(92) + chr(34))}'")  # same quoting as the reference launcher
        else:
            parts.append(f"--{f} {v.replace('{rank}', str(rank)).replace('{head}', HEAD_ADDR)}")
    return " ".join(parts)


def docker_cmd(env, args, rank, mounts=()):
    envs = " ".join(f"-e {k}={shlex.quote(v)}" if any(c in v for c in "()|") else f"-e {k}={v}" for k, v in env)
    binds = "".join(f"-v {m}:ro " for m in mounts)
    return ("docker run --rm --name flashnext --gpus all --network host --ipc host --shm-size 32g "
            "--device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1:-1 "
            f"-v {HF_CACHE}:/root/.cache/huggingface {binds}{envs} "
            f"--entrypoint bash {IMAGE} -lc \"{server_cmd(args, rank)}\"")


def script(cmd, rank, diff):
    return (f"#!/usr/bin/env bash\n# flashnext rank {rank}; diff from the reference baseline: {json.dumps(diff)}\n"
            "set -euo pipefail\ndocker rm -f flashnext >/dev/null 2>&1 || true\n" + cmd + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--flag", action="append", default=[])
    ap.add_argument("--del", dest="dels", action="append", default=[])
    ap.add_argument("--mount", action="append", default=[])
    a = ap.parse_args()
    if not HEAD_ADDR:
        sys.exit("set HEAD_ADDR to rank 0's address on the RoCE link (used for --dist-init-addr)")
    base_env, base_args = apply_diff([], [], [], [])
    reference = REFERENCE_RANK1.replace("{hf_cache}", HF_CACHE).replace("{head}", HEAD_ADDR)
    if docker_cmd(base_env, base_args, 1) != reference:
        sys.exit("self-check failed: the baseline no longer reproduces the reference rank-1 command")
    for m in a.mount:
        if m.count(":") != 1 or not all(p.startswith("/") for p in m.split(":")):
            sys.exit(f"--mount {m}: expected /host/path:/container/path")
    env, args = apply_diff(a.env, a.set, a.flag, a.dels)
    diff = {"env": a.env, "set": a.set, "flag": a.flag, "del": a.dels, "mount": a.mount}
    os.makedirs(a.outdir, exist_ok=True)
    for rank in (0, 1):
        path = os.path.join(a.outdir, f"serve-rank{rank}.sh")
        open(path, "w").write(script(docker_cmd(env, args, rank, a.mount), rank, diff))
        os.chmod(path, 0o755)
    json.dump(diff, open(os.path.join(a.outdir, "diff.json"), "w"), indent=1)
    shlex.split(docker_cmd(env, args, 0, a.mount))  # fails loudly on broken quoting
    print(f"wrote {a.outdir}/serve-rank0.sh, serve-rank1.sh  diff={json.dumps(diff)}")


if __name__ == "__main__":
    main()
