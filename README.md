<div align="center">

# W4A8C8-vLLM

**All-INT8 LLM serving on vLLM for GPUs that have INT8 tensor cores but no FP8**

INT4 weights · INT8 activations · a static INT8 KV cache read by our own CUDA attention kernels

[![vLLM 0.33](https://img.shields.io/badge/vLLM-0.33-30A2FF)](docs/ext/vllm-033.md)
[![GPU A100](https://img.shields.io/badge/GPU-A100%20%28sm__80%29-76B900)](#results)
[![kernels CUDA](https://img.shields.io/badge/kernels-CUDA-555555)](kvq/cuda)
[![models Qwen3](https://img.shields.io/badge/models-Qwen3%208B%20%7C%2030B--A3B%20%7C%20235B--A22B-6E56CF)](#results)

[**Walkthrough (中文)**](docs/WALKTHROUGH.md) · [**Results**](#results) · [**How it works**](#how-it-works) ·
[**Implementation log**](docs/LOG.md) · [**INT8 KV cache only (`int8-kvcache` branch)**](../../tree/int8-kvcache)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/q30-w4a8c8-dark.svg">
    <img alt="Qwen3-30B-A3B on one A100-80GB, BF16 against W4A8C8: weights 56.88 to 15.21 GiB, KV capacity 137k to 1,188k tokens, decode step 30% / 44% / 55% shorter at batch 1 / 16 / 64, prefill 29% shorter" src="docs/assets/q30-w4a8c8-light.svg" width="880">
  </picture>
</p>
<p align="center"><sub>
Speed: 1024-token prompts, 128 generated tokens, the whole batch sent at once, CUDA graphs on, two interleaved runs
averaged (<code>results/44-v033-speed4</code>), on plain GPTQ channelwise W4 weights. QDA's weights have the same format
and kernels. On them gsm8k reads 88.15 against BF16's 89.31. Drawn by <code>scripts/readme_figures.py</code>.
</sub></p>

## About

This repository serves LLMs fully in INT8 on vLLM 0.33, for cards that have INT8 tensor cores but no FP8. W4A8C8 is
measured on A100-80GB, SXM4 or PCIe as each container was assigned. INT8-only domestic accelerators have the same
constraint, but the CUDA kernels here do not carry over to them.

- **W4A8**: per-channel symmetric INT4 weights and dynamic per-token INT8 activations on vLLM's Humming kernel, for
  attention and every expert. The weights come from QDA recipes (rotation, GPTQ with an MSE clip, scale distillation).
- **C8**: a static per-channel INT8 KV cache with RoPE-pair K scales, written by a fused CUDA quantize-and-store
  kernel and read by INT8 tensor-core attention kernels (this repository's first round, [below](#first-round-c8-alone-on-qwen25-7b-vllm-032)).

The main model is Qwen3-30B-A3B. The same layout then serves Qwen3-235B-A22B on two A100s. Qwen3-8B (dense W4A8C8)
and Qwen2.5-7B (the first round of C8) came first and stay below as earlier checks. The first round's analysis
behind the C8 design was later repeated on the 30B. The plan and its constraints are in
[`docs/next-w4a8c8.md`](docs/next-w4a8c8.md), and [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md) tells the whole story in
Chinese. Everything here runs on vLLM 0.33 ([`docs/ext/vllm-033.md`](docs/ext/vllm-033.md)). The first two rounds of
the INT8 KV cache work, on vLLM 0.32 with a source patch, are also kept on their own on the
[`int8-kvcache`](../../tree/int8-kvcache) branch.

## Highlights

- **Qwen3-235B-A22B on two A100s instead of eight.** W4A8C8 at TP2 reads 86.13 on gsm8k (two runs) against 86.50 for
  BF16 on eight GPUs, −0.38 [−2.12, +1.36], with about the same KV room (282,000 against 297,680 tokens).
- **Qwen3-30B-A3B on one A100.** Weights 56.88 → 15.21 GiB, KV capacity 8.65x, decode step −55% at batch 64, prefill
  −29%. gsm8k is −1.16 [−2.29, −0.02] against BF16.
- **C8 costs nothing measurable.** On the 30B, C8 alone crosses zero against BF16 on HumanEval, MMLU, C-Eval, GPQA
  and gsm8k, thinking-mode AIME24 + AIME25 reads 76.67 against 74.58, and 32k teacher-forced NLL moves by −0.0002.
- **Own CUDA kernels.** A fused quantize-and-store kernel, an INT8 `mma.sync` decode attention kernel (2.18x
  FlashAttention 2 at 128 x 32k on the 30B's shape), an A100 prefill kernel straight on the INT8 pages, and a TMA-fed
  Hopper version of the decode kernel.
- **RoPE-pair K scales.** Per-channel K scales calibrated on short text clip at long positions: 24.2% K error at
  24k–32k on the 30B. One scale shared within each RoPE pair keeps it at 0.91% at every position.
- **Known gap.** On the 30B, HumanEval drops 5.49 points, all of it in the 4-bit weights (W4A16 on the same weights
  loses as much). Getting it back needs a new weight recipe. Not done.

## How it works

```mermaid
flowchart LR
    subgraph W4A8["W4A8: vLLM's Humming kernel"]
        A["activations to INT8<br/>dynamic, per token"] --> G["INT4 x INT8 GEMM<br/>attention projections,<br/>every expert"]
    end
    subgraph C8["C8: CUDA kernels in this repo"]
        S["fused quantize + store<br/>static per-channel scales,<br/>K: one scale per RoPE pair"] --> KV[("INT8 paged<br/>KV cache")]
        Q["q to INT8, one scale<br/>per 32 channels,<br/>K scale folded in"]
        KV --> D["decode, spec-decode verify:<br/>INT8 mma.sync attention"]
        KV --> P["prefill:<br/>INT8 QK, FP16 PV<br/>on the INT8 pages"]
        Q --> D
        Q --> P
    end
    G -- "K, V" --> S
    G -- "q" --> Q
```

- **Weights and activations.** vLLM's Humming kernel multiplies INT4 weights by INT8 activations, which are
  quantized per token at run time. On the 30B this covers attention and every expert. The dense 8B keeps down_proj
  in INT8 W8A8 on CUTLASS as the fallback tier.
- **Writing the cache.** One CUDA kernel quantizes the new K and V with static per-channel scales and stores them
  into vLLM's paged cache. K scales are shared within each RoPE channel pair (sqrt(m_i^2 + m_j^2) over the calibrated
  per-channel maxima), with no smoothing. Calibration only sees short positions, where the low-frequency RoPE pairs
  have barely rotated, so unpaired scales clip K once those pairs turn ([figure below](#the-c8-design-measured-again-on-the-30b)).
- **Reading the cache.** For the INT8 QK product the per-channel K scale is folded into q, and q is quantized with one
  scale per 32 channels (one k-step of the INT8 MMA) rather than one per row. A few large-bias K channels would
  otherwise set the step of a whole row ([`docs/ext/qgroup.md`](docs/ext/qgroup.md)). Short queries (decode,
  spec-decode verification: up to 8 tokens per request) run the INT8 tensor-core decode kernel. Long queries (prefill)
  run a prefill kernel straight on the INT8 pages on A100.
- **Plugging into vLLM.** A general plugin registers `kv_cache_dtype="int8_static"` through vLLM 0.33's
  `register_kv_cache_dtype` and the attention backend as `CUSTOM`, so vLLM's source is not patched.

## Contents

- [Results](#results)
  - [Qwen3-30B-A3B: whole-model W4A8C8](#qwen3-30b-a3b-whole-model-w4a8c8)
  - [Qwen3-30B-A3B: beyond gsm8k](#qwen3-30b-a3b-beyond-gsm8k)
  - [Qwen3-30B-A3B: C8 alone](#qwen3-30b-a3b-c8-alone)
  - [The C8 design, measured again on the 30B](#the-c8-design-measured-again-on-the-30b)
  - [Qwen3-235B-A22B on two A100s](#qwen3-235b-a22b-on-two-a100s)
  - [Loss at 32k context](#loss-at-32k-context)
  - [Expert parallelism and EPLB](#expert-parallelism-and-eplb)
  - [Dense check: Qwen3-8B](#dense-check-qwen3-8b)
  - [First round: C8 alone on Qwen2.5-7B (vLLM 0.32)](#first-round-c8-alone-on-qwen25-7b-vllm-032)
- [Compatibility](#compatibility)
- [Plan status](#plan-status)
- [Repository layout](#repository-layout)
- [Running](#running)

## Results

Accuracy gaps are paired: two configurations answer the same questions, runs of one configuration are averaged per
question, and the 95% interval of the gap comes from a bootstrap over questions (`scripts/paired_runs.py`,
`scripts/eval_summary.py`).

### Qwen3-30B-A3B: whole-model W4A8C8

One A100-80GB, vLLM 0.33. Details: [`docs/ext/moe-w4a8.md`](docs/ext/moe-w4a8.md) sections 4–9.

| | BF16 | W4A8C8 |
|---|---|---|
| gsm8k strict | 89.31 | 88.15 (four runs over two QDA recipes, 87.87–88.63) |
| gap to BF16 per question, 95% CI | | −1.16 [−2.29, −0.02] |
| weights | 56.88 GiB | 15.21 GiB (−73%) |
| KV capacity | 137k tokens | 1,188k tokens (8.65x) |
| decode step (TPOT), batch 1 / 16 / 64 | 7.57 / 16.59 / 29.28 ms | 5.28 / 9.28 / 13.22 ms (−30% / −44% / −55%) |
| prefill, 64 / 256 prompts | 2.35 / 9.24 s | 1.67 / 6.54 s (−29%) |
| 32k teacher-forced ΔNLL, all / wikitext (QDA round 1; [Loss at 32k context](#loss-at-32k-context)) | | +0.0031 / +0.0248 |

- The loss comes with W4A8, not with C8. With plain GPTQ weights it is −2.08 [−3.41, −0.72], and there the 4-bit
  weights carry it: W4A16 reads as low as W4A8 (every GPTQ W4 reading is 86.2–87.7, `docs/ext/moe-w4a8.md` section 6).
  QDA's weights nearly halve the gap, and the interval just excludes zero. With QDA's weights W4A16 (two runs, one on
  Marlin and one on Humming) is −0.30 [−1.55, +0.99] against BF16 and W4A8 is −0.68 [−1.48, +0.08] against W4A16, so
  on gsm8k whether the remaining point sits in the 4-bit weights or in the INT8 activations is not settled. The two
  QDA recipes cannot be told apart (round 2 minus round 1: −0.19 [−1.44, +1.06]), so pooling them only narrows the
  interval. Humming's W4A8 GEMM is not batch-invariant, and one W4 configuration read twice moves by up to 1.5 points,
  so single readings do not rank W4 configurations.
- C8 costs nothing measurable. On BF16 weights it turns 31 questions wrong and 25 right (p ≈ 0.50). On QDA's weights,
  W4A8C8 against W4A8 is −0.08 [−0.99, +0.83] (round 1) and −0.64 [−1.48, +0.19] (round 2).
- Prefill is 29% shorter. In a per-kernel profile (`docs/ext/moe-w4a8.md` section 5, BF16 KV) the channelwise INT8 MoE
  GEMM runs at 53% of the A100's INT8 peak, 1.95x the BF16 MoE GEMM; group-128 W4A8 reaches only 30%.
- In decode the 4-bit weights cut 22%–44% of a step (W4A8 against BF16, batch 1–64). C8 cuts another 11% / 23% / 46%
  at batch 1 / 64 / 256, as attention reads more KV. At batch 256 BF16 runs out of KV, while W4A8C8 takes 25.64 ms
  per step.
- Speed was measured on the plain GPTQ weights. QDA's weights have the same format and kernels and were not timed
  separately. Thinking-mode AIME was read only for C8 alone ([below](#qwen3-30b-a3b-c8-alone)).

<details>
<summary>Setup</summary>

Channelwise W4 weights from QDA (R1 + R2 rotation, GPTQ with the hmse clip; the second recipe adds scale_kd).
Attention and every expert run on Humming with dynamic per-token INT8 inputs, and C8 is calibrated on the rotated
model. gsm8k 5-shot strict on all 1319 questions is paired per question with the BF16 run (`scripts/paired_runs.py`).
Speed: 1024-token prompts, 128 generated tokens, the whole batch sent at once, memory utilization 0.9, CUDA graphs on,
two interleaved runs averaged (`results/44-v033-speed4`). The table's gsm8k and speed runs got the SXM4 card.

</details>

### Qwen3-30B-A3B: beyond gsm8k

QDA round-1 weights, non-thinking. Details: [`docs/ext/q30-evals.md`](docs/ext/q30-evals.md). C8 alone (BF16 weights)
and W4A8 alone (BF16 KV) are the two halves of W4A8C8. **Bold**: the interval excludes zero.

| | BF16 | C8 | W4A8 | W4A8C8 | W4A8C8 vs BF16 | W4A8C8 vs W4A8 |
|---|---|---|---|---|---|---|
| HumanEval (164, pass@1) | 92.68 | 92.07 | 88.41 | 87.20 | **−5.49 [−9.15, −2.44]** | −1.22 [−3.66, +1.22] |
| MMLU (3,000 of 14,042, two runs pooled) | 83.47 | 83.25 | 82.80 | 82.30 | **−1.17 [−2.02, −0.32]** | −0.50 [−1.18, +0.18] |
| C-Eval val (1,346) | 81.35 | 81.72 | 80.31 | 80.53 | −0.82 [−2.38, +0.74] | +0.22 [−1.26, +1.78] |
| GPQA-Diamond (198 x 8, avg@8) | 47.98 | 48.61 | 44.95 | 46.65 | −1.33 [−3.91, +1.14] | +1.70 [−0.44, +3.79] |
| gsm8k strict (1,319) | 89.31 | 88.86 | 88.32 | 88.25 | −1.06 [−2.35, +0.23] | −0.08 [−0.99, +0.83] |

- C8 on top of W4A8 cannot be told apart from W4A8 on any of the five. W4A8 without C8 is already −4.27
  [−7.32, −1.22] on HumanEval (no problem gained, 7 lost) and −3.03 [−5.81, −0.32] on GPQA.
- W4A8 quantizes both the weights (INT4) and the activations (INT8). To split the two, the same QDA weights ran as
  W4A16 on the same Humming kernels with BF16 activations (`results/56-q30-w4a16`):

  | | W4A16 | W4A16 vs BF16 | W4A8 vs W4A16 | W4A8C8 vs W4A16 |
  |---|---|---|---|---|
  | HumanEval | 87.20 | **−5.49 [−9.15, −2.44]** (0 gained / 9 lost) | +1.22 [0.00, +3.05] (2 / 0) | 0.00 [−1.83, +1.83] |
  | GPQA-Diamond avg@8 | 47.29 | −0.69 [−3.47, +1.96] | **−2.34 [−4.67, −0.13]** | −0.63 [−2.78, +1.52] |
  | gsm8k (W4A16: Humming 88.78, Marlin 89.23) | 89.01 | −0.30 [−1.55, +0.99] | −0.68 [−1.48, +0.08] | −0.76 [−1.67, +0.15] |

  - The code loss is all in the 4-bit weights. W4A16 already loses 5.49 points on HumanEval, as many as W4A8C8, and
    neither INT8 activations nor C8 adds to it.
  - GPQA does not separate the halves. W4A8 is 2.34 under W4A16, but W4A8C8, whose activations are quantized the
    same way, is only 0.63 under it. C8 should not raise accuracy, so the 2.34 is read as a low W4A8 reading rather
    than an activation loss (inferred, not rerun).
  - On gsm8k every gap is under a point and crosses zero.
  - Getting the code points back means a new weight recipe (searched on the 30B itself, with code in the calibration
    data). Not done.
- The plan's target, within 1 point of BF16, is missed on HumanEval and MMLU. The gsm8k, C-Eval and GPQA intervals are
  too wide to say either way. The QDA recipes were searched on Qwen3-8B by KL and checked there with gsm8k and MMLU;
  on the 30B only gsm8k had been read, so the drop on code showed up only here.

<details>
<summary>Setup, noise control and cost</summary>

Each configuration ran on one A100-80GB (PCIe or SXM4, as assigned). Everything is greedy except GPQA (temperature
0.6, eight samples per question). Differences are paired per question, with a 95% bootstrap interval over questions
(`scripts/q30_evals_summary.py`). gsm8k here is round 1 alone (two runs each for W4A8 and W4A8C8), so it differs from
the table above.

- Greedy MMLU is not batch-invariant in vLLM. BF16 run again with the prompts shuffled moves 0.47 points (84 questions
  gained, 98 lost), and only 5.3% of the outputs match word for word. So every configuration ran MMLU twice, and the
  table pools both runs per question.
- 2%–4% of the MMLU and C-Eval answers reach the 1024-token cap, and 12%–19% of the GPQA samples reach 2048. An answer
  without a final "Answer: X" counts as wrong in every column.
- Billed $9.04, plus about $2.9 for the MMLU reruns and $0.9 for W4A16 (both estimated before those bills closed).

</details>

### Qwen3-30B-A3B: C8 alone

BF16 weights with our static INT8 KV against BF16 KV on FlashAttention 2. Details:
[`docs/ext/q30-c8.md`](docs/ext/q30-c8.md).

| | BF16 KV (FA2) | C8 |
|---|---|---|
| decode attention at the 30B shape (32 q / 4 KV heads), 128 x 32k | 5563 us | 2553 us: 2.18x (1.20x–2.25x over 23 points) |
| pure-decode step, 1k x 32 / 16k x 6 / 32k x 3 | 22.47 / 16.60 / 18.02 ms | 19.30 / 13.37 / 13.85 ms (−14% / −19% / −23%) |
| KV capacity | 137,376 tokens | 275,536 tokens (2.01x) |
| capacity-bound throughput, 64 x (6k + 1k) | 642 tok/s (19 at once) | 1,040 tok/s (38 at once): 1.62x |
| AIME24 + AIME25 thinking, avg@8 (60 problems x 8) | 74.58 | 76.67: +2.08 [−1.04, +5.42] |
| AIME24 / AIME25 | 79.17 / 70.00 | 80.83 / 72.50 |
| AIME generation throughput, KV-bound (AIME24 / AIME25) | 889 / 831 tok/s | 1,427 / 1,347 tok/s (1.61x / 1.62x) |
| draft-model spec decode acceptance (Qwen3-0.6B, k = 4, gsm8k 500) | 76.1% | 76.4% |
| PD over NCCL (gsm8k 500): page checksums equal | 500 / 500 | 500 / 500 |

- The kernel gains most where KV is large: 1.93x–2.25x at 1M tokens of KV or more. A pure-decode step is only 5%–23%
  shorter, against 13%–35% on Qwen2.5-7B. In the 30B the expert weights take most of a step and C8 speeds up attention
  only (inferred).
- Doubling the KV room doubles the requests in flight. Throughput rises 1.62x rather than 2x because each step of the
  larger batch is longer. The AIME runs, bound by KV the same way, give the same ratio.
- AIME does not drop: both tasks' intervals cross zero (Qwen3-8B was AIME24 −1.67 [−6.25, +2.92], AIME25 0). The
  30B's answers are long, 17.6k tokens on average on AIME25. Of 480 samples, 34 BF16 and 26 C8 samples hit the 32k
  cap and count as wrong.
- Short tasks do not drop either (C8 column of the [beyond gsm8k](#qwen3-30b-a3b-beyond-gsm8k) table). Every interval
  against BF16 crosses zero: HumanEval −0.61 [−2.44, +1.22], MMLU −0.22 [−0.87, +0.42], C-Eval +0.37 [−1.04, +1.78],
  GPQA +0.63 [−1.45, +2.78], gsm8k −0.45 [−1.59, +0.68].
- The scales are calibrated on gsm8k train, and gsm8k test is one of the evaluations. Scales calibrated on 128 AIME
  problems from 2015–2023 (thinking) or on 512 UltraChat first turns do no better. They cannot be told apart from the
  gsm8k scales on HumanEval, C-Eval, GPQA and gsm8k, and are lower on MMLU (−0.83 [−1.53, −0.15] and
  −1.02 [−1.70, −0.35] against BF16, two runs pooled). Why was not looked into. The default stays the gsm8k scales.
- Spec decode ran on the V1 model runner. Paired flips against no speculation are single digits (BF16 +4 / −2, C8
  +2 / −5). PD covered BF16 KV, C8 and the whole-model W4A8C8. All three moved every page byte for byte, and consumer
  against colocated flips +4 / −2, +4 / −2 and +4 / −4.

<details>
<summary>Setup and cost</summary>

A100-SXM4-80GB, except the 32k x 3 pure-decode point, which got an A100 80GB PCIe for both arms, so its ratio holds
but its milliseconds do not compare with the other rows. vLLM 0.33, CUDA graphs on (FULL_AND_PIECEWISE) in every run.
The K scales are RoPE-pair per-channel scales calibrated on the BF16 model, with q quantized in groups of 32 channels,
on the CUDA kernels. Billed about $29.8, $25.27 of it AIME.

</details>

### The C8 design, measured again on the 30B

The choices behind C8 (per-channel scales, static calibration, RoPE-pair K scales) were first made on Qwen2.5-7B
([first round](#first-round-c8-alone-on-qwen25-7b-vllm-032)). The same measurements were repeated on Qwen3-30B-A3B,
non-thinking, with the gsm8k-calibrated scales of every 30B C8 run above. Details:
[`docs/ext/q30-study.md`](docs/ext/q30-study.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/q30-k-error-dark.svg">
    <img alt="K INT8 error by token position on Qwen3-30B-A3B: per-channel max scales rise from 0.70% to 24.24% at 24k-32k, with smooth-K from 1.02% to 33.61%, RoPE-pair scales stay at 0.91-0.93%" src="docs/assets/q30-k-error-light.svg" width="880">
  </picture>
</p>

| | per-head | per-token-head | per-channel |
|---|---|---|---|
| K INT8 round-trip error, mean of 48 layers (per-tensor 3.06%) | 2.59% | 1.52% | **0.63%** |
| attention output error, dynamic scales, KV quantized only (real decode dumps, 5 layers) | 7.67% | 3.57% | **1.50%** |
| NLL delta of the same, GSM8K / AIME24 answers | +0.0031 / +0.0018 | +0.0009 / +0.0004 | +0.0008 / +0.0002 |

- **Granularity.** Per-channel scales cut the attention output error 5.1x against per-head. K's large values sit
  in channels, not heads: in each layer (worst head) the largest channel is 4.2–51x
  the median channel, while the heads' maxima differ by 1.0–2.5x. smooth-K barely helps on the 30B (1.50% → 1.46%); on
  Qwen2.5-7B it took the INT8-arithmetic error from 8.29% to 2.21%. Qwen2.5's K carries a channel offset shared across
  tokens, probably from its qkv bias, which Qwen3 does not have (inferred, not checked).
- **Dynamic against static.** Against FA2 on BF16's own greedy answers (GSM8K 200 questions, 57,975 tokens; AIME24 30
  problems, 83,640 tokens): dynamic per-channel with INT8 QK and PV is +0.0008 / +0.0001, the static default
  (RoPE-pair K, CUDA kernels) +0.0017 / +0.0007, 0.0009 / 0.0006 more. Accuracy does not see it: GSM8K 1319 (0-shot chat)
  95.07 against BF16 94.69, +0.38 [−0.38, +1.14] (flips +15 / −10). Dynamic accuracy was not run, since the PyTorch
  attention it swaps in runs eager only and is slow on the 30B.
- **Long positions** (figure). The calibration answers stay within 1k tokens, where the low-frequency RoPE pairs have
  barely turned. On a 32k wikitext document, per-channel max K scales clip 1.37% of K values at 24k–32k and the K error
  reaches 24.2% (smooth-K: 2.36% clipped, 33.6%). RoPE-pair scales clip nothing and stay at 0.91–0.93% in every
  segment. An R1 reasoning chain gives the same (25.4% against 0.91%). In 32k teacher-forced NLL (26 documents,
  712,092 tokens), per-channel max scales are +0.0000 within 1k and take the 16k–32k segment from 1.04 to 4.89 (+3.86;
  smooth-K +4.31). RoPE-pair scales are −0.0003 there and −0.0002 overall. The short NLL already shows it: on AIME24
  answers (up to 3,584 tokens) per-channel max is +0.0020 against RoPE-pair's +0.0007, while on the short GSM8K
  answers it is the tightest (+0.0005).
- **Compatibility, C8 alone.** On 256 GSM8K questions sharing one 5-shot prefix, C8 reads 91.80 without caching and
  92.97 with prefix caching (90.4% and 98.8% of prompt tokens hit) and with 256-token chunked prefill. BF16 reads
  92.19–92.58 across the same four, so the gaps are a few questions. With 512-token chunks C8's short NLL moves by
  0.00002. TP2 and PP2 on 2x A100: NLL delta against BF16 +0.0013 / +0.0005 and +0.0015 / +0.0009 (TP1 +0.0017 /
  +0.0007); GSM8K 1319 C8 95.53 against 94.92 (+0.61 [−0.15, +1.36]) and 95.45 against 94.84 (+0.61 [−0.08, +1.29]).
  Spec decode and PD are in the C8-alone table above; DP2 and EP ran with W4A8C8 ([EP section](#expert-parallelism-and-eplb)).

<details>
<summary>Setup and cost</summary>

The short-NLL runs and the R1 reasoning-chain K errors got an A100 80GB PCIe, the rest A100-SXM4-80GB. The figure is
drawn from `results/57-q30-kvstudy/long_kv_wikitext.json` by `scripts/readme_figures.py`. Billed about $7, estimated
from the GPU gate's hours (the bill had not settled).

</details>

### Qwen3-235B-A22B on two A100s

The 30B-A3B layout with QDA's round-1 recipe (the 235B rotation runs shard by shard, [`waq/qda/README.md`](waq/qda/README.md)),
C8 recalibrated on the rotated model at TP2. gsm8k is read and paired as for the 30B, against BF16 on eight GPUs.
Details: [`docs/ext/moe-w4a8.md`](docs/ext/moe-w4a8.md) sections 10–11.

| | GPUs | weights per GPU | KV tokens | gsm8k strict | vs BF16 (95% CI) |
|---|---|---|---|---|---|
| BF16 | 8 (TP8) | 54.92 GiB | 297,680 | 86.50 | |
| W4A16 (Marlin) | 2 (TP2) | 55.92 GiB | 136,768 | 86.28 | −0.23 [−2.12, +1.67] |
| W4A8 | 2 (TP2) | 55.92 GiB | 140,928 | 86.35, 86.81 | +0.08 [−1.67, +1.82] |
| **W4A8C8** | 2 (TP2) | 55.92 GiB | 282,000 | 85.97, 86.28 | **−0.38 [−2.12, +1.36]** |

- W4A8C8 serves the 235B on a quarter of the GPUs with about the same KV room, and its gsm8k cannot be told apart
  from BF16; C8 on top of W4A8 is −0.45 [−1.71, +0.76]. The same configuration run twice flips 68–72 questions each
  way, against 160–175 for any configuration against BF16.
- On 30B-A3B the same layout is −1.16 [−2.29, −0.02]. The two intervals overlap, so this does not show the 235B
  tolerates quantization better.
- Only gsm8k was read on the 235B. Its speed was measured only between two-GPU layouts
  ([Expert parallelism and EPLB](#expert-parallelism-and-eplb)), not against BF16 on eight GPUs.

### Loss at 32k context

Teacher-forced NLL on 26 sequences of up to 32k tokens: 6 wikitext-103 documents and 20 R1 AIME answers, 712,092
tokens in all. vLLM 0.33 on A100-80GB, with each model's final weights and scales. The rows give ΔNLL against BF16 of
the same model. On the 235B they are against its W4A8, since BF16 needs eight GPUs. Details:
[`docs/ext/long-context.md`](docs/ext/long-context.md).

| model | configuration | all 26 | wikitext (6) | R1 answers (20) | positions 16k–32k |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | BF16 (NLL) | 0.9061 | 1.9568 | 0.5182 | 1.0375 |
| | C8 | −0.0002 | +0.0011 | −0.0007 | −0.0003 |
| | W4A8 | +0.0015 | +0.0209 | −0.0056 | +0.0009 |
| | W4A8C8 | +0.0031 | +0.0248 | −0.0049 | +0.0033 |
| Qwen3-235B-A22B (TP2) | W4A8 (NLL) | 0.7411 | 1.6033 | 0.4228 | 0.8173 |
| | W4A8C8 | +0.0004 | +0.0017 | 0.0000 | +0.0003 |
| Qwen3-8B | BF16 (NLL) | 0.8881 | 2.0579 | 0.4563 | 1.0028 |
| | C8 | −0.0005 | −0.0009 | −0.0004 | −0.0007 |
| | W4A8 | −0.0069 | +0.0034 | −0.0107 | −0.0132 |
| | W4A8C8 | −0.0072 | +0.0038 | −0.0113 | −0.0134 |

- C8 adds no loss at 32k. C8 alone is −0.0002 on the 30B and −0.0005 on the 8B. No position bucket moves by more
  than 0.0031, and the 16k–32k bucket is no worse than the short ones. On top of W4A8, C8 adds +0.0015 (30B), +0.0004
  (235B) and −0.0003 (8B).
- W4A8 shows on wikitext: +0.0209 on the 30B (about 1%), +0.0034 on the 8B. It stays flat over positions (+0.015 to
  +0.029 per bucket on the 30B). W4A8 quantizes both weights and activations, and W4A16 was not run here, so which
  half this comes from is not separated.
- On the R1 answers, W4A8 has a lower NLL than BF16, more so at later positions. The cause was not looked into, so
  that column is not read as "no loss" from W4A8. Wikitext is the column to read.
- Billed $4.35, plus $0.72 for an interrupted first start.

### Expert parallelism and EPLB

W4A8C8 as above, on 2x A100. Speed: 1024-token prompts, 128 generated tokens, the total batch split evenly over the
engines, two runs in opposite order averaged (`scripts/bench_ep.py`). Details:
[`docs/ext/moe-w4a8.md`](docs/ext/moe-w4a8.md) section 12.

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

### Dense check: Qwen3-8B

Dense W4A8C8 was built first, on A100-80GB and vLLM 0.33. Its weights are QDA's round-2 recipe (R1 + R2 rotation, a
row-scale GPTQ step written in the loop, scale_kd), with down_proj in INT8 W8A8 on CUTLASS as the fallback tier.
Details: [`docs/ext/w4a8c8.md`](docs/ext/w4a8c8.md).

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
  dominates and C8 does most of the work (`docs/tables/decode_bytes.md` in the separate `wa-quant` repository, which
  is not published).
- C8 alone on Qwen3-8B, thinking-mode AIME: AIME24 avg@8 75.42 BF16 / 73.75 int8 (paired 95% CI [−6.25, +2.92]),
  AIME25 66.25 / 66.25; KV-bound generation about 2x faster ([`docs/ext/qwen3-c8.md`](docs/ext/qwen3-c8.md)).

### First round: C8 alone on Qwen2.5-7B (vLLM 0.32)

Static per-channel INT8 KV cache for decode attention on a GPU without FP8 (A100), built
the way the course describes: analyse the KV distribution, write a PyTorch golden
reference, verify INT8 numerics in PyTorch (dynamic quantization), move to static scales
inside vLLM, then write the kernels (fused quantize + cache write, q quantization, INT8
tensor-core paged attention; first in Triton, then in CUDA, which is what remains) and measure
accuracy and speed end to end, plus every extension item (calibration under TP, CUDA graphs,
speculative decoding, PD disaggregation, W8A8/W4A16, MLA). This round is also kept on its own, on vLLM 0.32 with a
source patch, on the [`int8-kvcache`](../../tree/int8-kvcache) branch.

Short queries (decode, spec-decode verification: up to 8 tokens per request) run the INT8
tensor-core decode kernel; on H100 with 8 or more requests a TMA-fed version of it. Long queries
(prefill) run a prefill kernel straight on the INT8 pages on A100; on H100 they are dequantized into
a temporary bf16 cache for FlashAttention 3. The Triton kernels are kept at tag `triton-backend`.

The earlier default, per-channel max with smooth-K, matched bf16 on short benchmarks but failed on long reasoning
chains (AIME 0%): calibration only sees short positions, where the low-frequency RoPE pairs have barely rotated. See
[`docs/ext/evals.md`](docs/ext/evals.md). Qwen3, which has no qkv bias, shows the same: short-calibrated per-channel K
scales reach 27% error at 24k–32k positions on Qwen3-8B, RoPE-pair scales stay at 0.96–0.99%
([`docs/ext/qwen3-c8.md`](docs/ext/qwen3-c8.md)); on Qwen3-30B-A3B it is 24.2% against 0.91%, and the 16k–32k NLL goes
from 1.04 to 4.89 ([section above](#the-c8-design-measured-again-on-the-30b)). With one q scale per row instead of
one per 32 channels the NLL delta is +0.0044 short / +0.015 at 32k; with groups +0.0005 / +0.0012
([`docs/ext/qgroup.md`](docs/ext/qgroup.md)).

Accuracy with the default configuration on the final kernels (Qwen2.5-7B-Instruct, vLLM 0.32.0, A100-80GB unless
noted; greedy unless noted):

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
than earlier runs ([`docs/ext/prefill-kernel.md`](docs/ext/prefill-kernel.md) has FA2 1126 / int8 1684 tok/s from
another one); the last two rows were measured with one q scale per row ([`docs/ext/serving.md`](docs/ext/serving.md)).

## Compatibility

vLLM features checked with C8 and with W4A8C8 (all on vLLM 0.33). ✅ means the run passed: accuracy or NLL as without
the feature, or every KV page byte for byte equal after transfer. — means not checked separately.

| | C8, Qwen2.5-7B | C8, Qwen3-30B-A3B | W4A8C8, Qwen3-8B | W4A8C8, Qwen3-30B-A3B | W4A8C8, Qwen3-235B-A22B |
|---|:---:|:---:|:---:|:---:|:---:|
| CUDA graphs | ✅ | ✅ | ✅ | ✅ | ✅ |
| prefix caching | ✅ | ✅ | — | — | — |
| chunked prefill | ✅ | ✅ | — | — | — |
| ngram spec decode | ✅ | — | — | — | — |
| draft-model spec decode | ✅ <sup>1</sup> | ✅ | — | — | — |
| PD, ExampleConnector | ✅ | — | — | — | — |
| PD over NCCL (`kvq/pd_nccl.py`), page checksums | ✅ 500/500 | ✅ 500/500 | ✅ 1000/1000 <sup>2</sup> | ✅ 500/500 | — |
| TP2 | ✅ | ✅ | ✅ <sup>3</sup> | ✅ | ✅ (its base layout) |
| PP2 | ✅ | ✅ | — | — | — |
| DP2 | ✅ | — | — | ✅ (DP2 + EP2) | DP2 + EP2 runs; speed only |
| EP2 (TP2 + EP2) | — | — | — | ✅ | ✅ <sup>4</sup> |

<sub>
1. An int8 target with a BF16 draft passes on the V1 runner and fails on vLLM 0.33's default V2 runner: its draft
speculator swaps the KV dtype but not the attention backend.<br>
2. Over two runs; consumer against colocated +18 / −25 combined, inside the flips of one configuration run twice.<br>
3. Paired against TP1, p = 0.16.<br>
4. EP first read −1.55 under TP2; with the experts on W4A16, EP matches TP2 (+0.27 [−0.80, +1.36]). See
<a href="#expert-parallelism-and-eplb">Expert parallelism and EPLB</a>.<br>
The 30B rows of TP2, TP2 + EP2 and DP2 + EP2 match TP1 on gsm8k within ±1.1. Details: <code>docs/LOG.md</code> steps
17, 19, 21 and 23, <code>docs/ext/moe-w4a8.md</code> section 12, <code>docs/ext/q30-c8.md</code> section 3,
<code>docs/ext/q30-study.md</code> section 5.
</sub>

## Plan status

| step | write-up | state |
|---|---|---|
| 1. port to vLLM 0.33 (`register_kv_cache_dtype` instead of a source patch) | [`vllm-033.md`](docs/ext/vllm-033.md) | ✅ done; Qwen2.5-7B regression passes |
| 2. C8 on Qwen3 (KV distribution to 32k, calibration, q groups, 32k NLL, thinking-mode AIME) | [`qwen3-c8.md`](docs/ext/qwen3-c8.md), [`q30-c8.md`](docs/ext/q30-c8.md), [`q30-study.md`](docs/ext/q30-study.md), [`long-context.md`](docs/ext/long-context.md) | ✅ done |
| 3. W/A on A100 (ladder, Humming path, QDA recipes, fallback tier) | `wa-quant` `docs/LOG.md` steps 25–32 (separate, unpublished repository), [`waq/qda/`](waq/qda) | ✅ done |
| 4. dense W4A8C8 (accuracy, capacity, speed) | [`w4a8c8.md`](docs/ext/w4a8c8.md) | ✅ done |
| 5. MoE (Qwen3-30B-A3B, then 235B), with EP and EPLB | [`moe-w4a8.md`](docs/ext/moe-w4a8.md) | ✅ done; EP and EPLB measured and not adopted on two A100s |
| 6. parallelism and compatibility | [Compatibility](#compatibility) | ✅ done |

## Repository layout

| path | what |
|---|---|
| `modal_app.py` | runs any command from this repo on a Modal GPU on top of `vllm/vllm-openai:v0.33.0`; project 5's checkpoints are mounted read-only at `/wq` |
| `kvq/vllm_plugin.py` | vLLM general plugin: registers `kv_cache_dtype="int8_static"` (vLLM 0.33's `register_kv_cache_dtype`; on 0.32 a source patch, see the `int8-kvcache` branch) and the CUSTOM backend, installs capture/override hooks |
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
| `waq/` | from project 5 (`wa-quant`): `mmlu_fast.py`; `waq/qda/` holds the QDA recipes and the custom row-scale GPTQ step behind the W4A8 weights |
| `scripts/eval_wa.py`, `flips_wa.py`, `probe_wa.py` | W/A x C accuracy in project 5's harness (gsm8k per question), paired flip test, which scheme / kernel / input format each Linear runs |
| `scripts/w4a8c8_*.sh` | the step-4 runs: calibration on the W4A8 model, the four arms, speed |
| `scripts/probe_moe.py`, `make_moe_proxy.py`, `ext_moe.sh` | step 5: MoE expert kernels and their real input format, the INT8 proxy of channelwise W4 experts |
| `scripts/ext_ep.sh`, `bench_ep.py`, `ep_load_sim.py` | EP accuracy and speed on 2x A100, routing capture and the offline EPLB simulation |
| `scripts/ext_30b.sh`, `ext_long.sh`, `q30_evals_summary.py` | C8 alone on Qwen3-30B-A3B (speed, AIME, spec decode, PD, and the first round's study repeated); the 30B multi-dataset evals and their summary; 32k NLL of every final configuration |
| `scripts/readme_figures.py` | the two README figures, drawn from `results/` as light and dark SVGs in `docs/assets/` |
| `tests/` | golden-reference, INT8-reference, kernel and CUDA-graph tests |
| `results/<step>/` | raw outputs of every GPU run (JSON, logs, plots) |

## Running

```bash
# any script on a GPU (results land in results/<run-id>/)
modal run modal_app.py --cmd "python3 -m pytest -q tests" --run-id tests --gpu A100-80GB

# W4A8C8 on Qwen3-30B-A3B: channelwise W4 attention and experts on Humming with INT8 inputs, static INT8 KV.
# vLLM 0.33 asserts group-wise weights on this MoE path; `drop_assert` in scripts/ext_moe.sh removes that line first.
VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8"}' \
KVQ_SCALES=/cache/scales/qwen3-30b-a3b-moe_qda1_w4pc-a8/math_per_channel_rope_pair.safetensors \
KVQ_CFG=B_channel_qgroup32 KVQ_KERNEL=cuda \
python3 -c "from vllm import LLM; LLM('/cache/ckpt/moe_qda1_w4pc_a8attn', moe_backend='humming',
            linear_backend='humming', kv_cache_dtype='int8_static', attention_config={'backend': 'CUSTOM'})"

# W4A8C8 on Qwen3-8B: W4A8 weights on Humming, down_proj W8A8 on CUTLASS, static INT8 KV
KVQ_SCALES=/cache/scales/qwen3-8b-qda2-w4a8/math_per_channel_rope_pair.safetensors \
KVQ_CFG=B_channel_qgroup32 KVQ_KERNEL=cuda \
python3 -c "from vllm import LLM; LLM('/wq/ckpt/qda2_w4pc_down8_w4a8', kv_cache_dtype='int8_static',
            attention_config={'backend': 'CUSTOM'},
            kernel_config={'linear_backend_per_quant': {'mixed_precision': 'humming'}})"

# redraw the README figures (no GPU, no third-party packages)
python3 scripts/readme_figures.py
```
