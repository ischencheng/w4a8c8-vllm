#!/bin/bash
# Prefill kernel end to end: prefill time (ctx x batch points, out_len 16) and capacity-bound throughput
# (512 x 6k+1k) for FA2 bf16, the earlier long path (KVQ_LONG=fa2) and the prefill kernel, one container.
set -x
S=/cache/scales/qwen2.5-7b/math_per_channel_max_smooth.safetensors
INT8='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
OURS="--env KVQ_SCALES=$S --env KVQ_KERNEL=cuda --env KVQ_CFG=B_channel_smooth"
PTS="4096:64,128;16384:16,32"
if [ "${TESTS:-1}" = 1 ]; then
  python -m pytest -q --tb=line tests/test_prefill_kernel.py tests/test_cuda_kernels.py tests/test_cudagraph.py 2>&1 | tail -5
fi
python3 scripts/bench_e2e.py --label fa2_bf16 --points "$PTS" --out-len 16
python3 scripts/bench_e2e.py --label ours_fa2path --points "$PTS" --out-len 16 $OURS --env KVQ_LONG=fa2 --llm "{$INT8}"
python3 scripts/bench_e2e.py --label ours_prefill --points "$PTS" --out-len 16 $OURS --llm "{$INT8}"
if [ "${TPUT:-1}" = 1 ]; then
  python3 scripts/bench_e2e.py --label fa2_bf16 --throughput 512 --llm '{"max_num_seqs":512}'
  python3 scripts/bench_e2e.py --label ours_fa2path --throughput 512 $OURS --env KVQ_LONG=fa2 --llm "{$INT8,\"max_num_seqs\":512}"
  python3 scripts/bench_e2e.py --label ours_prefill --throughput 512 $OURS --llm "{$INT8,\"max_num_seqs\":512}"
fi
