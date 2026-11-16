#!/bin/bash
# H100 pure-decode TPOT, Qwen2.5-7B: bf16 (vLLM's default backend), INT8 with the sm_80 kernel
# (KVQ_SM90=0), INT8 with the Hopper kernel (KVQ_SM90_CFG=${CFG:-0}). Same container, arms in turn.
set -x
# The int8 arm uses the project default (scripts/kvq_env.sh, RoPE-pair scales); its results/ from before
# the switch were measured with KVQ_VARIANT=smooth.
source scripts/kvq_env.sh
PTS="${PTS:-1024:1;4096:128;16384:32}"
python3 scripts/bench_e2e.py --label bf16 --pure --repeat 3 --points "$PTS"
python3 scripts/bench_e2e.py --label int8_sm80 --pure --repeat 3 --points "$PTS" $OURS --env KVQ_SM90=0 --llm "{$INT8}"
python3 scripts/bench_e2e.py --label int8_sm90 --pure --repeat 3 --points "$PTS" $OURS --env KVQ_SM90=1 \
  --env KVQ_SM90_CFG=${CFG:-0} --env KVQ_SM90_MINCH=${MINCH:-8} --llm "{$INT8}"
