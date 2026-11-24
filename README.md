# W4A8C8 on vLLM for GPUs without FP8

All-INT8 W4A8C8 serving on vLLM 0.33 for cards that have INT8 tensor cores but no FP8, measured on an
A100-SXM4-80GB (the INT8-only domestic accelerators have the same constraint, but the CUDA kernels here do not
carry over to them):

- **W4A8**: per-channel symmetric INT4 weights, dynamic per-token INT8 activations, on vLLM's Humming kernel; the
  weights come from QDA's recipe loop (rotation, a row-scale GPTQ, scale distillation), with down_proj in INT8 W8A8.
- **C8**: a static per-channel INT8 KV cache with RoPE-pair K scales, written by a fused CUDA quantize-and-store
  kernel and read by INT8 tensor-core attention kernels (this repository's first round, below).

The plan and its constraints are in `docs/next-w4a8c8.md`; `docs/WALKTHROUGH.md` tells the whole story in Chinese.
`master` keeps the first round on vLLM 0.32; this branch moves to vLLM 0.33 (`docs/ext/vllm-033.md`).

## Dense W4A8C8 (Qwen3-8B, A100-80GB, vLLM 0.33; `docs/ext/w4a8c8.md`)

| | BF16 | W4A8C8 |
|---|---|---|
| gsm8k 5-shot (1319), mean of repeated runs | 87.68 (2 runs) | 86.99 (5 runs, 86.43–87.57) |
| gap to BF16 per question, 95% CI | | 0.69 points [−0.59, +1.97] |
| MMLU (14,042) / wikitext PPL | 74.88 / 12.743 | 73.83 / 12.781 |
| weights | 15.27 GiB | 6.41 GiB (−58%) |
| KV capacity | 365.6k tokens | 854k tokens (2.34x) |
| pure-decode TPOT, 1k x 1 / 4k x 64 / 4k x 128 | 11.08 / 38.20 / 84.58 ms (KV-limited) | 5.75 / 19.90 / 34.52 ms |
| capacity-bound throughput, 512 x (6k + 1k) | 728 tok/s (55 requests at once) | 1423 tok/s (128): 1.95x |
| short-prompt throughput, 500 x (1k + 256) | 2330 tok/s | 3689 tok/s: 1.58x |

- C8 costs nothing measurable on any weight configuration (C8 against C16 on the same weights: every paired
  p ≥ 0.11). The W/A side carries the loss: 4.3 gsm8k points for plain GPTQ W4A8, 0.69 on average for the final
  recipe. Humming's W4A8 GEMM is not batch-invariant, so one W4A8 configuration read five times spans 86.43–87.57
  (66–76 questions flip between two runs); the plan's target, within 1 gsm8k point of BF16, holds on the mean but
  the 95% interval reaches 1.97 points, so it is not claimed with confidence.
- At small batch the weights dominate the bytes read and W4A8 halves the step; at large batch x long context the KV
  dominates and C8 does most of the work (`../wa-quant/docs/tables/decode_bytes.md`).

## MoE W4A8C8 (Qwen3-235B-A22B, A100-SXM4-80GB; `docs/ext/moe-w4a8.md` sections 10–12)

Whole-model channelwise W4 from QDA's round-1 recipe (rotation + GPTQ hmse; the 235B rotation runs shard by shard,
`waq/qda/README.md`), attention on Humming W4A8, experts on Humming with INT8 inputs, C8 recalibrated on the
rotated model. gsm8k 5-shot strict on all 1319 questions, each run paired per question with the BF16 run; runs of
one configuration averaged per question, 95% interval from a bootstrap over questions.

| | GPUs | weights per GPU | KV tokens | gsm8k strict | vs BF16 (95% CI) |
|---|---|---|---|---|---|
| BF16 | 8 (TP8) | 54.92 GiB | 297,680 | 86.50 | |
| W4A16 (Marlin) | 2 (TP2) | 55.92 GiB | 136,768 | 86.28 | −0.23 [−2.12, +1.67] |
| W4A8 | 2 (TP2) | 55.92 GiB | 140,928 | 86.35, 86.81 | +0.08 [−1.67, +1.82] |
| **W4A8C8** | 2 (TP2) | 55.92 GiB | 282,000 | 85.97, 86.28 | **−0.38 [−2.12, +1.36]** |

- W4A8C8 serves the 235B on a quarter of the GPUs with about the same KV room, and its gsm8k cannot be told apart
  from BF16; C8 on top of W4A8 is −0.45 [−1.71, +0.76]. The same configuration run twice flips 68–72 questions each
  way, against 160–175 for any configuration against BF16.
- On 30B-A3B the same layout is −1.16 [−2.27, −0.02] (four runs over two QDA recipes; plain GPTQ −2.08). The two
  intervals overlap, so this does not show the 235B tolerates quantization better.
- Only gsm8k was read on the 235B. Its speed was measured only between two-GPU layouts (next section), not against
  BF16 on eight GPUs.

### Expert parallelism and EPLB (`docs/ext/moe-w4a8.md` section 12)

W4A8C8 as above, on 2x A100. Speed: 1024-token prompts, 128 generated tokens, the total batch split evenly over the
engines, two runs in opposite order averaged (`scripts/bench_ep.py`).

| 30B-A3B | KV tokens per engine | decode ms per step, B = 2 / 32 / 128 / 512 | prefill s, B = 32 / 128 / 512 |
|---|---|---|---|
| two replicas, one GPU each | 1,058,224 × 2 | 5.28 / 9.19 / **13.19** / **25.03** | **0.44** / **1.67** / **6.55** |
| TP2 | 2,448,400 | **5.21** / **8.83** / 13.68 / 27.72 | 0.67 / 2.46 / 9.71 |
| TP2 + EP2 | 2,442,352 | 6.18 / 9.37 / 13.84 / 27.85 | 0.65 / 2.44 / 9.50 |
| DP2 + EP2 | 1,189,600 × 2 | 7.19 / 10.44 / 15.00 / 29.75 | 0.62 / 2.05 / 8.07 |

| 235B | KV tokens per engine | decode ms per step, B = 2 / 32 / 128 | prefill s, B = 2 / 32 / 128 |
|---|---|---|---|
| TP2 | 148,208 | **13.2** / **34.8** / **54.5** | 0.46 / 3.01 / 11.47 |
| TP2 + EP2 | 142,752 | 17.1 / 36.8 / 64.2 | 0.45 / 3.05 / 11.62 |
| DP2 + EP2 | 30,288 × 2 | 20.2 / 39.2 / 131.0 (queued) | 0.39 / 3.01 / 10.82 |

- EP runs on Humming W4A8. TP2 + EP2 switches the experts to HummingGroupedExperts (forcing the indexed class also
  works), and DP2 + EP2 runs too. Every rank's experts take dynamic per-token INT8 inputs.
- EP does not pay on two A100s. On 30B-A3B two independent replicas are fastest: EP2 is 5%–19% slower in decode at
  B = 128 / 512 and 23%–48% slower in prefill, so the 30B is not served with EP. On the 235B, which needs two GPUs,
  TP2 + EP2 is 30% / 6% / 18% slower than TP2 in decode at B = 2 / 32 / 128, with prefill within 1%–2%. DP2 + EP2
  keeps a full copy of attention and dense weights on each rank, leaving 30,288 KV tokens per engine, so B = 128 queues.
- Accuracy (gsm8k, all 1319 questions; `scripts/ep_smoke.py` uses its own 5-shot prompts, so its numbers do not compare
  with the lm-eval table above):
  - 30B-A3B against TP1 (two runs, 88.40): TP2 −0.08 [−1.14, +0.99], TP2 + EP2 +0.15 [−0.64, +0.91],
    DP2 + EP2 −0.11 [−0.91, +0.68].
  - 235B: TP2 + EP2 first read −1.55 [−2.55, −0.57] under TP2. A control with the experts on W4A16 removes it. With
    W4A16 experts, EP matches TP2 (+0.27 [−0.80, +1.36]). Under EP, INT8 expert inputs match W4A16 (−0.38 [−1.40, +0.63]).
    The outlier is TP2 W4A8, 1.44 [+0.38, +2.50] above TP2 W4A16, so there is no evidence that EP adds error. Whether
    that outlier is chance or the finer per-token INT8 scale of down_proj's input under TP was not separated.
- EPLB is not added. Routing was captured with vLLM 0.33's `enable_return_routed_experts`: 30B on one GPU and 235B
  at TP2, on gsm8k, chat and code. An offline simulation then compared linear, random, vLLM's `DefaultEplbPolicy` and
  a per-step oracle.
  - Even a perfect dynamic EPLB, re-placing from live traffic, saves at most 1.3% of decode and 3% of prefill at EP2.
    At EP4 the bounds are 3%–8% of prefill and 3.8% of decode. These end-to-end bounds scale the simulated imbalance by
    the MoE GEMM share of a step (up to 59% of a 235B decode step), measured at TP2 or on one GPU rather than under EP
    (inferred).
  - A placement trained on one workload gains about 0 on another, so an offline static re-ordering does not help.
  - Routing statistics stay the same across quantization (per-layer expert load correlation 0.996) and EP (0.9996).
  - In vLLM 0.33 only the Triton WNA16 MoE backend supports EPLB. Humming's four expert tensors are expert-major and
    contiguous, which suits EPLB's whole-row swaps (inferred; EPLB was not run).
- An EP Mega MoE is not built. In a 235B TP2 + EP2 decode step at B = 64, MoE GEMM takes 55%, communication 7% and
  small kernels 14%. Fusing all communication and small kernels away would save at most about 21% (upper bound,
  inferred), and EP itself is slower than TP2 here.
- The ten EP and EPLB runs were billed $23.18 (as of 11-24 03:28 UTC).

## Steps of the plan

| step | write-up | state |
|---|---|---|
| 1. port to vLLM 0.33 (`register_kv_cache_dtype` instead of a source patch) | `docs/ext/vllm-033.md` | done; Qwen2.5-7B regression passes |
| 2. C8 on Qwen3 (KV distribution to 32k, calibration, q groups, 32k NLL, thinking-mode AIME) | `docs/ext/qwen3-c8.md` | done: AIME24 avg@8 75.42 BF16 / 73.75 int8 (paired 95% CI [−6.25, +2.92]), AIME25 66.25 / 66.25; KV-bound generation about 2x faster |
| 3. W/A on A100 (ladder, Humming path, QDA recipes, fallback tier) | `../wa-quant/docs/LOG.md` steps 25–32, `waq/qda/` | done |
| 4. dense W4A8C8 (accuracy, capacity, speed) | `docs/ext/w4a8c8.md` | done |
| 5. MoE (Qwen3-30B-A3B, then 235B) | `docs/ext/moe-w4a8.md` | done. EP runs on Humming W4A8 but loses on two A100s: to two replicas on 30B-A3B, to TP2 on 235B (decode 6%–30% slower). EPLB measured and not added: a perfect dynamic EPLB saves at most 1.3% of decode and 3% of prefill at EP2, and an offline static placement gains about 0. EP Mega MoE not built: communication plus small kernels are about 21% of a 235B decode step (table above). 30B-A3B whole-model channelwise W4A8C8 (attention and experts on Humming with INT8 inputs) with QDA weights: gsm8k about 1.1 points under BF16 89.31 (four readings over two QDA recipes, −1.16 [−2.27, −0.02]; plain GPTQ −2.08 [−3.45, −0.76]); C8's cost inside the noise; weights 56.88 → 15.21 GiB, KV 8.7x, prefill time −31% (2.35 → 1.62 s, about 1.45x), decode step time at batch 64 −55% (29.3 → 13.2 ms, about 2.2x). 235B (Qwen3-235B-A22B): W4A8C8 on 2x A100 against BF16 on 8x, gsm8k strict 86.13 (two runs) vs 86.50, −0.38 [−2.12, +1.36]; KV 282,000 vs 297,680 tokens (table above) |
| 6. parallelism and compatibility | `docs/LOG.md` steps 17 and 19, `docs/ext/moe-w4a8.md` section 12 | C8 only: prefix caching, chunked prefill, ngram and draft-model spec decode, PD (ExampleConnector; NCCL with page checksums equal on 500/500 requests), TP2 / PP2 / DP2 pass; an int8 target with a BF16 draft passes on the V1 runner and fails on vLLM 0.33's default V2 runner (its draft speculator swaps the KV dtype but not the attention backend). W4A8C8: TP2 passes (paired against TP1 p = 0.16), CUDA graphs on in every run; PD passes (page checksums equal on 1000/1000 requests over two runs; consumer vs colocated +18 / −25 combined, inside the flips of one configuration run twice). MoE W4A8C8 under EP: TP2, TP2 + EP2 and DP2 + EP2 match TP1 on 30B-A3B gsm8k (within ±1.1); on 235B, EP matches TP2 once the experts' INT8 inputs are controlled for (W4A16 experts +0.27 [−0.80, +1.36]) |

## C8 alone (first round)

Static per-channel INT8 KV cache for decode attention on a GPU without FP8 (A100), built
the way the course describes: analyse the KV distribution, write a PyTorch golden
reference, verify INT8 numerics in PyTorch (dynamic quantization), move to static scales
inside vLLM, then write the kernels (fused quantize + cache write, q quantization, INT8
tensor-core paged attention; first in Triton, then in CUDA, which is what remains) and measure
accuracy and speed end to end, plus every extension item (calibration under TP, CUDA graphs,
speculative decoding, PD disaggregation, W8A8/W4A16, MLA).

Short queries (decode, spec-decode verification: up to 8 tokens per request) run the INT8
tensor-core decode kernel; on H100 with 8 or more requests a TMA-fed version of it. Long queries
(prefill) run a prefill kernel straight on the INT8 pages on A100; on H100 they are dequantized into
a temporary bf16 cache for FlashAttention 3. The Triton kernels are kept at tag `triton-backend`.

K scales are shared within each RoPE channel pair (sqrt(m_i^2 + m_j^2) over the calibrated
per-channel maxima), with no smoothing. The earlier default, per-channel max with smooth-K, matched
bf16 on short benchmarks but failed on long reasoning chains (AIME 0%): calibration only sees short
positions, where the low-frequency RoPE pairs have barely rotated. See `docs/ext/evals.md`. Qwen3, which has no
qkv bias, shows the same: short-calibrated per-channel K scales reach 27% error at 24k–32k positions, RoPE-pair
scales stay at 0.96–0.99% (`docs/ext/qwen3-c8.md`).
For the INT8 QK product the per-channel K scale is folded into q, and q is quantized with one scale
per 32 channels (one k-step of the int8 MMA) rather than one per row: a few large-bias K channels set
the step of a whole row otherwise (NLL delta +0.0044 short / +0.015 at 32k; with groups +0.0005 /
+0.0012). See `docs/ext/qgroup.md`.

### Results (Qwen2.5-7B-Instruct, vLLM 0.32.0, A100-80GB unless noted)

Accuracy with the default configuration on the final kernels (greedy unless noted):

| | bf16 (FA2) | static INT8 KV (ours) |
|---|---|---|
| GSM8K (1319, CUDA graphs) | 92.19% | 91.66% |
| HumanEval (164, pass@1) | 82.32% | 82.93% |
| MMLU (14,042, 0-shot CoT) | 74.95% | 74.87% |
| GPQA diamond (198 x 8 samples) | 33.65% | 33.96% |
| AIME24 + AIME25, DeepSeek-R1-Distill-Qwen-7B, avg@8 | 47.29% | 46.46% (95% CI of the difference [-4.6, +3.1]) |
| teacher-forced NLL delta, GSM8K / AIME answers | 0 | +0.0005 / +0.0010 (one q scale per row: +0.0044 / +0.0049) |
| teacher-forced NLL delta, 32k-token sequences | 0 | +0.0012 (one q scale per row: +0.015; smooth-K: +0.106) |

Speed and capacity (rows with two int8 numbers: q groups, the default / one q scale per row):

| | bf16 | static INT8 KV (ours) |
|---|---|---|
| KV capacity | 1.03M tokens | 2.07M tokens |
| decode attention, 128 x 32k (A100) | 5604 us | 2567 / 2559 us |
| decode attention, 128 x 32k (H100; FA3 with FP8 KV: 1643 us) | | 1615 / 1534 us |
| prefill attention, 16k / 32k (A100) | 10.73 / 41.78 ms | 11.31 / 44.31 ms (row: 9.85 / 38.48 ms) |
| prefill, 16k ctx x 32 requests | 43.86 s | 44.19 / 42.60 s |
| pure-decode TPOT, 4k ctx x 128 requests (A100 / H100) | 34.25 / 16.76 ms | 23.65 / 12.21 ms (row: 23.64 / 11.97) |
| capacity-bound throughput (512 x 6k+1k) | 991 tok/s | 1475 / 1490 tok/s |
| online serving 4096/512 at concurrency 256: throughput, TPOT p50 (row) | 692 tok/s, 343 ms | 1369 tok/s, 165 ms |
| PD disaggregation over NCCL: bytes per token, decode-side TPOT (row) | 57,344 B, 26.3 ms | 28,672 B, 22.9 ms |

Prefill 16k x 32 and the throughput row ran in one container (`results/36-qgroup-e2e`), which was slower
than earlier runs (`docs/ext/prefill-kernel.md` has FA2 1126 / int8 1684 tok/s from another one); the
last two rows were measured with one q scale per row (`docs/ext/serving.md`).

## Layout

| path | what |
|---|---|
| `modal_app.py` | runs any command from this repo on a Modal GPU on top of `vllm/vllm-openai:v0.33.0`; project 5's checkpoints are mounted read-only at `/wq` |
| `kvq/vllm_plugin.py` | vLLM general plugin: registers `kv_cache_dtype="int8_static"` (vLLM 0.33's `register_kv_cache_dtype`; on 0.32 a source patch, see `master`) and the CUSTOM backend, installs capture/override hooks |
| `kvq/capture.py` | stage 2: records what vLLM writes into the KV cache (stats, samples, decode dumps) |
| `kvq/quant.py` | symmetric INT8 at per_tensor / per_head / per_channel / per_token / per_token_head |
| `kvq/ref_attn.py` | stage 3: bf16 golden paged attention (`run_paged` does paging, `attend` does math) |
| `kvq/int8_ref.py` | stage 4: implementation A (quant-dequant) and B (INT8 arithmetic) in PyTorch |
| `kvq/override.py` | stage 5: swap vLLM's attention math for the PyTorch versions (dynamic / static bisect) |
| `kvq/scales.py` | static scales: from calibration stats (RoPE-pair K by default), rank merging (TP / PP / DP, MLA), file format, TP sharding |
| `kvq/rope.py` | RoPE layout (NeoX / interleaved, rotary dim) from the model config, checked against the loaded vLLM model |
| `kvq/vllm_int8/backend.py` | stage 6: the INT8 attention backend (`AttentionBackendEnum.CUSTOM`) |
| `kvq/cuda/int8_kv.cu`, `kvq/cuda_kernels.py` | stage 7: fused quant+cache, q quant (per row or per 32-channel group), INT8 `mma.sync` attention for short queries, page dequantization; head_dim 64 / 80 / 96 / 128 / 256 |
| `kvq/cuda/int8_prefill.cu` | long-query attention on the INT8 pages (int8 QK, fp16 PV), the A100 prefill path |
| `kvq/cuda/int8_sm90.cu` | Hopper decode / verification kernel: TMA loads, a producer warp, mbarrier pipeline |
| `kvq/pd_nccl.py` | KV connector that sends each prompt's pages GPU to GPU over NCCL (PD disaggregation) |
| `kvq/mla.py` | MLA (DeepSeek-V2-Lite) latent-cache analysis, fake-quant hook and references |
| `scales/` | calibrated static scales for Qwen2.5-7B: the default `math_per_channel_rope_pair`, and the earlier smooth-K files (math and text calibration) |
| `scripts/` | capture, analysis, calibration, evaluation, benchmarks, extension runs; `kvq_env.sh` holds the default config (`KVQ_VARIANT=row` / `smooth` for the earlier ones); `gpu_gate.py` caps concurrent Modal GPU spend |
| `waq/` | from project 5 (`../wa-quant`): `mmlu_fast.py`; `waq/qda/` holds the QDA recipes and the custom row-scale GPTQ step behind the W4A8 weights |
| `scripts/eval_wa.py`, `flips_wa.py`, `probe_wa.py` | W/A x C accuracy in project 5's harness (gsm8k per question), paired flip test, which scheme / kernel / input format each Linear runs |
| `scripts/w4a8c8_*.sh` | the step-4 runs: calibration on the W4A8 model, the four arms, speed |
| `scripts/probe_moe.py`, `make_moe_proxy.py`, `ext_moe.sh` | step 5: MoE expert kernels and their real input format, the INT8 proxy of channelwise W4 experts |
| `tests/` | golden-reference, INT8-reference, kernel and CUDA-graph tests |
| `results/<step>/` | raw outputs of every GPU run (JSON, logs, plots) |

## Running

```bash
# any script on a GPU (results land in results/<run-id>/)
modal run modal_app.py --cmd "python3 -m pytest -q tests" --run-id tests --gpu A100-80GB

# W4A8C8: W4A8 weights on Humming, down_proj W8A8 on CUTLASS, static INT8 KV
KVQ_SCALES=/cache/scales/qwen3-8b-qda2-w4a8/math_per_channel_rope_pair.safetensors \
KVQ_CFG=B_channel_qgroup32 KVQ_KERNEL=cuda \
python3 -c "from vllm import LLM; LLM('/wq/ckpt/qda2_w4pc_down8_w4a8', kv_cache_dtype='int8_static',
            attention_config={'backend': 'CUSTOM'},
            kernel_config={'linear_backend_per_quant': {'mixed_precision': 'humming'}})"
```
