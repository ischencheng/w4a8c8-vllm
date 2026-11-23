# INT8 KV cache for vLLM 0.32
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
positions, where the low-frequency RoPE pairs have barely rotated. See `docs/ext/evals.md`.
For the INT8 QK product the per-channel K scale is folded into q, and q is quantized with one scale
per 32 channels (one k-step of the int8 MMA) rather than one per row: a few large-bias K channels set
the step of a whole row otherwise (NLL delta +0.0044 short / +0.015 at 32k; with groups +0.0005 /
+0.0012). See `docs/ext/qgroup.md`.

`docs/WALKTHROUGH.md` walks through the code, results and problems (in Chinese); `docs/ext/` has one
write-up per second-round topic.


## Results (Qwen2.5-7B-Instruct, vLLM 0.32.0, A100-80GB unless noted)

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
| `modal_app.py` | runs any command from this repo on a Modal GPU on top of `vllm/vllm-openai:v0.32.0` |
| `patches/vllm-0.32.0-int8-static-kv.patch` | the only vLLM source change: registers `kv_cache_dtype="int8_static"` |
| `kvq/vllm_plugin.py` | vLLM general plugin: registers the CUSTOM backend, installs capture/override hooks |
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
| `tests/` | golden-reference, INT8-reference, kernel and CUDA-graph tests |
| `results/<step>/` | raw outputs of every GPU run (JSON, logs, plots) |

## Running

```bash
# any script on a GPU (results land in results/<run-id>/)
modal run modal_app.py --cmd "python3 -m pytest -q tests" --run-id tests --gpu A100-80GB

# static INT8 KV in vLLM
KVQ_SCALES=/cache/scales/qwen2.5-7b/math_per_channel_rope_pair.safetensors \
KVQ_CFG=B_channel_qgroup32 KVQ_KERNEL=cuda \
python3 -c "from vllm import LLM; LLM('Qwen/Qwen2.5-7B-Instruct', kv_cache_dtype='int8_static',
            attention_config={'backend': 'CUSTOM'})"
```
