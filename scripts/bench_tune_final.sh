#!/bin/bash
# Tuned decode kernel on Qwen2.5-7B (A100): GSM8K 1319 (CUDA graphs) and pure-decode TPOT, interleaved
# against the kernel before tuning (KVQ_CUDA_SRC=scripts/_prev_kernel/base.cu) and FA2 bf16.
set -x
S=/cache/scales/qwen2.5-7b/math_per_channel_max_smooth.safetensors
INT8='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
OURS="--env KVQ_SCALES=$S --env KVQ_KERNEL=cuda --env KVQ_CFG=B_channel_smooth"
BASE="--env KVQ_CUDA_SRC=/root/repo/scripts/_prev_kernel/base.cu"
PTS=${PTS:-"1024:32;4096:128;16384:1,32"}
python3 scripts/run_eval.py --label tuned_int8 --task gsm8k --max-tokens 1024 $OURS --llm "{$INT8}"
python3 scripts/compare_runs.py /cache/refs/qwen2.5-7b/eval_fa2_gsm8k.jsonl $OUT/eval_tuned_int8_gsm8k.jsonl \
  > $OUT/compare_fa2_tuned_int8.json
for r in 1 2; do
  python3 scripts/bench_e2e.py --label base_int8_r$r --pure --repeat 2 --points "$PTS" $OURS $BASE --llm "{$INT8}"
  python3 scripts/bench_e2e.py --label tuned_int8_r$r --pure --repeat 2 --points "$PTS" $OURS --llm "{$INT8}"
done
python3 scripts/bench_e2e.py --label fa2_bf16 --pure --repeat 2 --points "$PTS"
