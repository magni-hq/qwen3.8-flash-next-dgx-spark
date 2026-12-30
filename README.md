# Qwen3.8-Flash-Next NVFP4 on two DGX Sparks

Measurements and a tuning kit for [`RadixArk/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) served by SGLang across two DGX Spark (GB10) nodes, tensor-parallel over a direct 200 Gb/s RoCE cable. The goal is more output tok/s and lower time to first token (TTFT) with no loss on GSM8K.

**Status, 2026-11-23:**
- The untouched server is measured.
- Every candidate lever has a crash-and-quality verdict from a proxy box.
- The restart batch is staged.
- No tuned configuration has run on the Sparks yet.

## The server under test
- Image `lmsysorg/sglang:qwen38flashnext`: SGLang `0.0.0.dev1+g593134d17`, FlashInfer 0.6.18, torch 2.13 (CUDA 13.0). Checkpoint revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594`.
- TP2 across the two nodes (`--nnodes 2`), with NEXTN speculation at 3 steps and 4 draft tokens. Chunked prefill is 4096, max-running-requests is 6, and the radix cache is off.
- The full launch line is in [`kit/mkcmd.py`](kit/mkcmd.py), which rebuilds it byte for byte.
- **The model:** 48 layers, of which 36 are Gated DeltaNet (GDN) and 12 are full attention (2 KV heads, head_dim 256).
  - Hidden size 2560; vocabulary 248,320.
  - MoE: 512 experts, top-10, expert width 640, plus a shared expert.
- **NVFP4 covers only the routed experts.** Attention, GDN, the shared expert, gates, embeddings and lm_head stay BF16. A decode token reads about 7.2 GB of BF16 weights and 1.46 GB of experts.
- **Memory per GPU:** weights 72.4 GB, KV cache 7.3 GB for 600k tokens (12 KB per token), GDN state 0.37 GB for 6 slots. About 28 GB stays free after CUDA graphs. A boot takes about 8 minutes.

## Baseline: the untouched server
Random-word prompts, 256 output tokens, `ignore_eos`:

| prompt tokens | users | out tok/s | TTFT mean / p99 | TPOT |
|---|---|---|---|---|
| 930 | 1 | 57.6 | 0.39 / 0.39 s | 15.9 ms |
| 938 | 2 | 92.6 | 0.50 / 0.67 s | 19.0 ms |
| 936 | 4 | 135.8 | 0.78 / 1.26 s | 24.4 ms |
| 935 | 6 | 168.3 | 1.62 / 8.55 s | 25.4 ms |
| ~935 | 16 | 157.8 | 14.7 / 22.2 s | 32.4 ms |
| ~935 | 32 | 161.1 | 35.2 / 46.9 s | 33.4 ms |
| 7,008 | 1 | 37.7 | 2.35 s | 17.4 ms |
| 13,986 | 1 | 29.8 | 4.67 s | 15.4 ms |

Real text, one user. Acceptance comes from exact per-request verify counts returned by `/generate`:

| prompts | draft tokens accepted per round (of 4) | TPOT | tok/s per user |
|---|---|---|---|
| GSM8K | 3.50 | 16.8 ms | 60 |
| ShareGPT | 2.72 | 21.4 ms | 47 |

Other reads on the untouched server:
- ShareGPT at 6 users: 127 tok/s.
- GSM8K-100: 98 on both runs. A configuration passes at 96 or above.
- 4.8k-token prompts that share their first ~4.5k tokens, at 4 users, with the radix cache off: 0% cached, TTFT mean 4.1 s, p99 10.4 s.

## What the baseline shows
1. **The slot count caps throughput, not the GPUs.** From 5 users up, output holds at about 168 tok/s. At 16 and 32 users, requests queue and the first token takes 15–35 s.
2. **The 8.6 s p99 TTFT at 6 users comes from admission, not prefill.** A request sometimes waits with only 5 running and stays queued for about one full decode (about 6 s). Raising max-running-requests above the client count removes it.
3. **Prefill costs per token, not per chunk.** TTFT = 0.07 s + 0.333 ms × prompt tokens, flat from 7k to 14k tokens (about 3,000 tok/s). Bigger chunks can save at most about 6%.
4. **Random-word prompts flatter speculation.** They accept like GSM8K (3.5 of 4 drafts). Chat text accepts 2.72, so a single user gets 47 tok/s, not 65. Judge speculation on real text ([`kit/accept.py`](kit/accept.py)).
5. **At one user, decode sits about 40% above its bandwidth bound.** A round reads about 8.55 GB per GPU: 3.6 GB of dense BF16, about 2.7 GB of experts, and three draft steps of about 2.25 GB (the 0.64 GB lm_head shard each step). That is 35.6 ms at 240 GB/s, against about 58 ms measured.

## Lever verdicts, from a proxy box
A restart of the Sparks costs about 8 minutes of downtime, so every lever was booted first on a proxy: one box with 2× RTX PRO 6000, the same image, the same checkpoint revision, and TP2.
- Its GSM8K score (98) and its spec acceptance match the Sparks within 1%, so it settles crashes and quality.
- Its speed does not transfer: it has about 5× the memory bandwidth.

| lever | verdict | evidence |
|---|---|---|
| max-running 64, CUDA graphs to 64 | pass | 64 slots effective; GDN state 3.4 GB/GPU; GSM8K 98 |
| radix cache | pass | GSM8K 97. On the same shared-prefix prompts: 94% cached, TTFT 868 → 425 ms |
| FP8 for the BF16 linears ([overlay](kit/overlays/patch_fp8_dense.py)) | pass | About 225 linears per rank; GSM8K 97; acceptance unchanged. A/B: long-prompt TTFT −3 to −4%, 6 users +3% |
| TP-safe draft token map ([overlay](kit/overlays/patch_tp_hot_head.py)), 64k ids | pass | GSM8K 97; acceptance −3% on GSM8K, −5% on chat |
| all four together | pass under load | GSM8K 97; ran 16, 32 and 64 users with no errors |
| stock `--speculative-token-map` | crash | Device-side assert at TP2: the draft head slices a vocab-parallel shard with global ids |
| `--enable-mixed-chunk` | crash | Assert, then a CUBLAS error at 16 concurrent; both ranks die |
| speculation 4/5 and 5/6 | won't boot | QSA caps draft tokens at its compress ratio (4); today's 3/4 is the maximum |
| tree drafts (topk 2) | won't boot | ReplaySSM verify needs a linear draft chain |
| PP2 | won't boot | Pipeline parallelism is incompatible with speculative decoding here |
| speculation 2/3 | worse | Chat acceptance 2.74 → 2.32 |
| fp8 KV cache | rejected | GSM8K 96 (at the gate), acceptance −4%; KV is only 12 KB a token |

**Profile on the proxy** (rank 0, chat, one user): about 2,300 kernels per decode step.
- Shares of kernel time: dense BF16 GEMM about 27%, all-reduce 25%, MoE FP4 about 21%, the hyper-connection mix 7.5%, and GDN + attention + norms about 9%.
- CUPTI stretches each step about 10×, so trust the shares and counts, not the times.
- At about 5 µs a launch, 2,300 kernels set a floor of about 11 ms per round on any chip.

## What to expect from 64 slots (a prediction)
Each request's prompt is prefilled while decode waits. A 935-token prompt costs 0.31 s of both GPUs at any concurrency. Adding users shrinks each request's share of decode, but not that cost:

```
GPU-seconds per request (935 tokens in, 256 out)
6 users    prefill ███ 0.31 + decode ████████████ 1.21  → 168 tok/s (measured)
64 users   prefill ███ 0.31 + decode ███ ~0.28           → ~400 tok/s (predicted)
no limit   prefill ███ 0.31 + decode → 0                 → ~800 tok/s ceiling
```

- **Expect 1.8–2.7× throughput at 64 users (300–450 tok/s),** not the ~6× that a decode-only estimate gives.
  - The low end applies the proxy's measured gain: 711–741 tok/s at 6 users and 1,368 at 64 with the full stack, 1.85×.
  - The high end is the byte model of a 64-user decode round plus the same prefill cost.
- **The bigger win is latency under load.** At 32 users, TTFT should fall from 35 s to a few seconds. The proxy measured 0.84 s; scaled to the Sparks' speed, that is about 4 s.
- **After that, prefill is the limit.** FP8 on the dense layers bought only 3–4% on long prompts, so the next prefill lever needs a prefill profile on a GB10 first.

## The staged restart batch
- [`kit/mkcmd.py`](kit/mkcmd.py) generates each configuration as a diff on the reference launch line.
- [`kit/restart_pair.sh`](kit/restart_pair.sh) runs it on the rank-1 node:
  1. It checks the configuration while the old server still serves.
  2. It restarts both ranks and measures.
  3. On any failure, it puts the reference command back and verifies it.

| run | `mkcmd.py` flags on top of `--set max-running-requests=64 --set cuda-graph-max-bs=64` |
|---|---|
| rollback test | none, and without the two flags above: the reference configuration |
| R01 | none (adds the 16, 32 and 64-user cells) |
| R02 | `--set chunked-prefill-size=8192` |
| R03 | `--env NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1` (both RoCE ports) |
| R04 | `--del disable-radix-cache` (adds the shared-prefix bench) |
| R06 | `--env NCCL_MIN_NCHANNELS=8 --env NCCL_MAX_NCHANNELS=8` |
| R07 | `--set sampling-backend=flashinfer` |
| R08 | `--set attention-backend=triton` |
| R11 | the full stack: `--del disable-radix-cache --env 'FLASHNEXT_FP8_DENSE=(self_attn\|linear_attn\|shared_expert)' --set speculative-token-map=/flashnext/hot64k.pt`, with the two patched files and the token map mounted (`--mount`) |

`restart_pair.sh` exit codes:

| code | meaning |
|---|---|
| 0 | measured |
| 1 | nothing stopped |
| 2 | configuration failed; reference back and verified |
| 3 | reference back, arguments unverified |
| 4 | rollback failed |
| 5 | configuration up, measure failed |

## Kit
| file | runs on | what |
|---|---|---|
| [`fx.sh`](kit/fx.sh) | rank-1 node | Snapshot, or measure: bench, GSM8K-100 and real-text acceptance with 1 s GPU telemetry. Waits for an idle server first |
| [`accept.py`](kit/accept.py) | any | Real-text speculative acceptance, exact per request, from `/generate` |
| [`render_prompts.py`](kit/render_prompts.py) | any | Renders GSM8K and ShareGPT prompts with the checkpoint's own chat template, checked against the server's |
| [`loadwatch.py`](kit/loadwatch.py) | any | Samples the scheduler's running and waiting counters during a run |
| [`prefix_bench.py`](kit/prefix_bench.py) | any | Shared-prefix TTFT and cache-hit bench |
| [`mkcmd.py`](kit/mkcmd.py) | any | Exact launch scripts for both ranks from the reference plus a diff (self-checked) |
| [`restart_pair.sh`](kit/restart_pair.sh) | rank-1 node | Restart both ranks on a configuration, measure, and roll back by itself on any failure |
| [`e02_slots.sh`](kit/e02_slots.sh), [`e03_highconc.sh`](kit/e03_highconc.sh) | rank-1 node | The admission and high-concurrency experiments |
| [`overlays/`](kit/overlays) | both nodes | Anchor-checked patches to two SGLang files: online FP8 for the BF16 linears, and a TP-safe draft token map |
| [`vast/`](kit/vast) | proxy box | Serve one configuration in one box, then GSM8K, acceptance, bench and profile arms |
| [`summarize.py`](kit/summarize.py), [`trace_breakdown.py`](kit/trace_breakdown.py) | any | A table row per run; kernel-family shares from a torch profiler trace |

### Run the public measurement clients

Use Python 3.10+ on rank 1. Review the ShareGPT and GSM8K dataset terms before downloading. Keep the rendered prompts local. Set `URL` to your own rank 0 server before measuring.

```bash
python3 -m pip install Jinja2==3.1.6
python3 kit/prepare.py
python3 -m unittest discover -s kit -p test_clients.py
bash kit/fx.sh measure public-run
python3 kit/summarize.py kit/results public-run
```

These replacement clients do not reconstruct the historical measurements. They use seeded random words, streamed token usage, the first 100 GSM8K test questions with strict final-answer matching, and a newly sampled ShareGPT panel. Each plan cell specifies words, concurrent requests and total requests. The server must stream usage and honor `ignore_eos`. For the proxy scripts, copy the prepared kit and the contents of `kit/vast/` into `/root/kit/` on the proxy. Historical server logs and profiler traces are excluded.

## Results
- [`results/sparks/`](results/sparks): the untouched server.
  - **E01:** baseline, GSM8K, acceptance, server info and telemetry.
  - **E02:** slot admission, with the scheduler's counters.
  - **E03:** 16 and 32 users.
  - **E04:** the shared prefix.
- [`results/proxy-rtxpro6000/`](results/proxy-rtxpro6000): one folder per proxy arm, V0 to V19.
  - Each folder holds that arm's command, quality, acceptance and bench files.
  - `SUMMARY.txt` lists the arms in run order.
  - `server-errors.txt` holds the error lines of each arm that crashed or refused to boot.

Host addresses read `RANK0_HOST`. Acceptance records keep per-request counts and timings, not the prompt or reply texts.
