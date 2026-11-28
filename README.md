<div align="center">

# W4A8C8-vLLM

**All-INT8 LLM serving on vLLM for GPUs that have INT8 tensor cores but no FP8**

INT4 weights · INT8 activations · a static INT8 KV cache read by our own CUDA attention kernels

[![vLLM 0.33](https://img.shields.io/badge/vLLM-0.33-30A2FF)](#setup)
[![GPU A100](https://img.shields.io/badge/GPU-A100%20%28sm__80%29-76B900)](#results)
[![kernels CUDA](https://img.shields.io/badge/kernels-CUDA-555555)](kvq/cuda)
[![models Qwen3](https://img.shields.io/badge/models-Qwen3%208B%20%7C%2030B--A3B%20%7C%20235B--A22B-6E56CF)](#results)

[**Results**](#results) · [**How it works**](#how-it-works) · [**Setup**](#setup) ·
[**INT8 KV cache only (`int8-kvcache` branch)**](../../tree/int8-kvcache)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/q30-w4a8c8-dark.svg">
    <img alt="Qwen3-30B-A3B on one A100-80GB, BF16 against W4A8C8: weights 56.88 to 15.21 GiB, KV capacity 137k to 1,188k tokens, decode step 30% / 44% / 55% shorter at batch 1 / 16 / 64, prefill 29% shorter" src="docs/assets/q30-w4a8c8-light.svg" width="880">
  </picture>
</p>
<p align="center"><sub>
1024-token prompts, 128 generated tokens, CUDA graphs on, mean of two interleaved runs, plain GPTQ channelwise W4
weights (<code>results/44-v033-speed4</code>, drawn by <code>scripts/readme_figures.py</code>).
</sub></p>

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

- **W4A8.** Per-channel symmetric INT4 weights times dynamic per-token INT8 activations on vLLM's Humming kernel, for
  attention and every expert. The weights come from QDA recipes (rotation, GPTQ with an MSE clip, scale distillation;
  [`waq/qda/`](waq/qda)).
- **C8.** K and V are stored in INT8 with static per-channel scales from a short calibration run. K scales are shared
  within each RoPE channel pair: calibration only sees short positions, where the low-frequency pairs have barely
  rotated, so unpaired scales clip K once those pairs turn (figure below). For the INT8 QK product the K scale is
  folded into q, which gets one scale per 32 channels, one k-step of the INT8 MMA.
- **vLLM integration.** A general plugin registers `kv_cache_dtype="int8_static"` through vLLM 0.33's
  `register_kv_cache_dtype` and the attention backend as `CUSTOM`. vLLM's source is not patched.

## Results

Accuracy gaps are paired per question, with a 95% bootstrap interval over questions; **bold** intervals exclude zero.
Raw outputs of every run are under [`results/`](results).

### Qwen3-30B-A3B, whole-model W4A8C8, one A100-80GB

| | BF16 | W4A8C8 |
|---|---|---|
| gsm8k strict (1,319) | 89.31 | 88.15, **−1.16 [−2.29, −0.02]** |
| HumanEval (164, pass@1) | 92.68 | 87.20, **−5.49 [−9.15, −2.44]** |
| MMLU (3,000, two runs pooled) | 83.47 | 82.30, **−1.17 [−2.02, −0.32]** |
| C-Eval val (1,346) | 81.35 | 80.53, −0.82 [−2.38, +0.74] |
| GPQA-Diamond (198 x 8, avg@8) | 47.98 | 46.65, −1.33 [−3.91, +1.14] |
| weights / KV capacity | 56.88 GiB / 137k tokens | 15.21 GiB / 1,188k tokens |
| decode step, batch 1 / 16 / 64 | 7.57 / 16.59 / 29.28 ms | 5.28 / 9.28 / 13.22 ms |
| prefill, 64 / 256 prompts | 2.35 / 9.24 s | 1.67 / 6.54 s |

- The loss comes with W4A8, not with C8: W4A8C8 against W4A8 crosses zero on all five datasets. On HumanEval it is
  all in the 4-bit weights. W4A16 on the same weights and kernels reads 87.20 as well, no problem gained and 9 lost.
- gsm8k is four runs over two QDA recipes. Plain GPTQ weights are −2.08 [−3.41, −0.72]. HumanEval, MMLU, C-Eval and
  GPQA use the first recipe.
- Speed was measured on plain GPTQ weights, which have the same format and kernels as QDA's.

### Where the loss comes from: 8-bit against 4-bit weights

| | BF16 | W8A8 | W4A16 | W4A8 |
|---|---|---|---|---|
| Qwen3-30B-A3B gsm8k, BF16 KV | 89.31 | 89.99 | 89.01 | 88.32 |
| Qwen3-30B-A3B gsm8k, C8 | 88.86 | — | — | 88.25 |
| Qwen3-30B-A3B HumanEval, BF16 KV | 92.68 | — | 87.20 | 88.41 |
| Qwen3-30B-A3B HumanEval, C8 | 92.07 | — | — | 87.20 |
| Qwen2.5-7B gsm8k, BF16 KV | 92.19 | 92.34 | 90.98 | — |
| Qwen2.5-7B gsm8k, C8 | 91.89 | 92.19 (W8A8C8) | 90.90 | — |

8-bit weights read as BF16 does. The drop starts with the 4-bit weights. On HumanEval neither INT8 activations nor C8
adds to it. On gsm8k the W4 configurations sit within a point of each other and the paired intervals cross zero
(W4A8 against W4A16 −0.68 [−1.48, +0.08], W4A8C8 against W4A8 −0.08 [−0.99, +0.83]).

- The 30B's W4 columns use QDA's round-1 weights; on gsm8k W4A16 averages two runs, and W4A8 and W4A8C8 two runs each.
  Its W8A8 (INT8 weights and activations on Triton's INT8 MoE and CUTLASS) is a single run, and W8A8C8 was not run.
- The Qwen2.5-7B rows are single runs on vLLM 0.32 (W8A8 `RedHatAI/Qwen2.5-7B-Instruct-quantized.w8a8`, W4A16
  `Qwen/Qwen2.5-7B-Instruct-AWQ`) with the first round's C8 at the time: smooth-K scales, each model calibrated on its
  own (`results/11-wquant`, `results/06-static`).

### Qwen3-235B-A22B on two A100s

| | GPUs | KV tokens | gsm8k strict | vs BF16 |
|---|---|---|---|---|
| BF16 | 8 (TP8) | 297,680 | 86.50 | |
| W4A8 | 2 (TP2) | 140,928 | 86.35, 86.81 | +0.08 [−1.67, +1.82] |
| W4A8C8 | 2 (TP2) | 282,000 | 85.97, 86.28 | −0.38 [−2.12, +1.36] |

Only gsm8k was read on the 235B. Its 32k teacher-forced NLL is +0.0004 against its own W4A8.

### C8 alone, Qwen3-30B-A3B

BF16 weights; our INT8 KV against BF16 KV on FlashAttention 2.

| | BF16 KV | C8 |
|---|---|---|
| decode attention, 128 x 32k | 5563 us | 2553 us (2.18x) |
| pure-decode step, 1k x 32 / 16k x 6 / 32k x 3 | 22.47 / 16.60 / 18.02 ms | 19.30 / 13.37 / 13.85 ms |
| KV capacity | 137,376 tokens | 275,536 tokens (2.01x) |
| capacity-bound throughput, 64 x (6k + 1k) | 642 tok/s | 1,040 tok/s (1.62x) |
| AIME24 + AIME25, thinking, avg@8 | 74.58 | 76.67, +2.08 [−1.04, +5.42] |
| 32k teacher-forced ΔNLL, 712,092 tokens | | −0.0002 |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/q30-k-error-dark.svg">
    <img alt="K INT8 error by token position on Qwen3-30B-A3B: per-channel max scales rise from 0.70% to 24.24% at 24k-32k, with smooth-K from 1.02% to 33.61%, RoPE-pair scales stay at 0.91-0.93%" src="docs/assets/q30-k-error-light.svg" width="880">
  </picture>
</p>

In 32k teacher-forced NLL, unpaired per-channel scales take positions 16k–32k from 1.04 to 4.89. RoPE-pair scales
change them by −0.0003.

### Earlier checks

- **Dense Qwen3-8B, W4A8C8** (down_proj in INT8 W8A8 on CUTLASS): gsm8k 86.99 over five runs against 87.68, 0.69
  points [−0.59, +1.97]; weights 15.27 → 6.41 GiB; KV capacity 2.34x; capacity-bound throughput 728 → 1423 tok/s.
- **Qwen2.5-7B, C8 alone on vLLM 0.32** (the first round, kept on the [`int8-kvcache`](../../tree/int8-kvcache)
  branch): GSM8K 92.19% → 91.66%, HumanEval 82.32% → 82.93%, MMLU 74.95% → 74.87%; R1-Distill-Qwen-7B AIME24 + AIME25
  avg@8 47.29% → 46.46%; KV capacity 1.03M → 2.07M tokens; capacity-bound throughput 991 → 1475 tok/s.
- **Expert parallelism** on two A100s runs on Humming W4A8 but does not pay: two replicas beat TP2 + EP2 on the 30B,
  and TP2 beats TP2 + EP2 on the 235B. Even a perfect dynamic EPLB would save at most 1.3% of decode and 3% of prefill
  at EP2, so EPLB is not added.

## Compatibility

✅: accuracy or NLL as without the feature, or every KV page byte for byte equal after transfer. —: not checked.

| vLLM 0.33 feature | C8, Qwen2.5-7B | C8, Qwen3-30B-A3B | W4A8C8, Qwen3-8B | W4A8C8, Qwen3-30B-A3B | W4A8C8, Qwen3-235B-A22B |
|---|:---:|:---:|:---:|:---:|:---:|
| CUDA graphs | ✅ | ✅ | ✅ | ✅ | ✅ |
| prefix caching, chunked prefill | ✅ | ✅ | — | — | — |
| spec decode: ngram / draft model | ✅ / ✅ <sup>1</sup> | — / ✅ | — | — | — |
| PD over NCCL ([`kvq/pd_nccl.py`](kvq/pd_nccl.py)) | ✅ | ✅ | ✅ | ✅ | — |
| TP2 / PP2 | ✅ / ✅ | ✅ / ✅ | ✅ / — | ✅ / — | ✅ / — |
| DP2 | ✅ | — | — | ✅ (with EP2) | timed only (with EP2) |
| EP2 (TP2 + EP2) | n/a | — | n/a | ✅ | ✅ <sup>2</sup> |

<sub>1. An INT8 target with a BF16 draft passes on the V1 runner and fails on vLLM 0.33's default V2 runner, whose draft
speculator swaps the KV dtype but not the attention backend. 2. Once the experts' INT8 inputs are controlled for (W4A16
experts: +0.27 [−0.80, +1.36] against TP2).</sub>

## Setup

```bash
# in the vllm/vllm-openai:v0.33.0 image on an A100; the CUDA kernels compile on first use
pip install pytest matplotlib pandas datasets safetensors human-eval 'lm-eval==0.4.13'
KVQ_REPO=$PWD bash patches/install_plugin_stub.sh      # registers kvq as a vLLM general plugin
export OUT=/tmp/out VLLM_ALLOW_INSECURE_SERIALIZATION=1
python3 -m pytest -q tests

# static KV scales from 512 gsm8k train prompts, on the same weights you will serve
# (--llm passes a quantized model's LLM kwargs); writes <calib>_per_channel_rope_pair.safetensors
python3 scripts/calibrate.py --model Qwen/Qwen3-30B-A3B --tag qwen3-30b-a3b --calib math

# serve with W4A8C8: channelwise W4 checkpoint on Humming with INT8 inputs, static INT8 KV
VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8"}' \
KVQ_SCALES=<scales>.safetensors KVQ_CFG=B_channel_qgroup32 KVQ_KERNEL=cuda \
python3 -c "from vllm import LLM; LLM('<w4a8 checkpoint>', moe_backend='humming', linear_backend='humming',
            kv_cache_dtype='int8_static', attention_config={'backend': 'CUSTOM'})"
```

vLLM 0.33 asserts group-wise weights on the channelwise MoE path; `drop_assert` in
[`scripts/ext_moe.sh`](scripts/ext_moe.sh) removes that line first.

## Repository layout

| path | what |
|---|---|
| [`kvq/cuda/`](kvq/cuda) | the CUDA kernels: fused quantize + store, q quantization, INT8 decode attention, the A100 prefill kernel, the Hopper (TMA) decode kernel |
| [`kvq/vllm_plugin.py`](kvq/vllm_plugin.py), [`kvq/vllm_int8/`](kvq/vllm_int8) | the vLLM plugin and the INT8 attention backend |
| [`kvq/scales.py`](kvq/scales.py), [`kvq/rope.py`](kvq/rope.py) | static scales from calibration statistics (RoPE-pair K by default), rank merging under TP / PP / DP, RoPE layout |
| [`kvq/`](kvq) | also PyTorch references (golden paged attention, INT8 numerics), KV capture, the NCCL PD connector, MLA analysis |
| [`waq/qda/`](waq/qda) | the QDA weight recipes behind the W4A8 checkpoints |
| [`scripts/`](scripts) | calibration, evaluation, benchmarks and the run suites behind every result |
| [`tests/`](tests) | reference, kernel and CUDA-graph tests |
| [`results/`](results) | raw outputs of every GPU run |
