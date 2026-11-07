#!/bin/bash
# Extension 3.5(a), DP attention + expert parallelism on a MoE model that works in this image
# (Qwen3-30B-A3B-Instruct-2507, 128 experts, 4 kv heads; 2 GPUs). EP splits the experts, DP splits the
# requests and so the KV caches: each DP rank records its own and merge_ranks combines them.
# (Qwen1.5-MoE-A2.7B, scripts/ext_ep.sh, generates empty outputs in this image even in bf16.)
set -x
M=Qwen/Qwen3-30B-A3B-Instruct-2507
T=qwen3-30b-a3b
S=/cache/scales/$T
INT8='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
ENV="--env KVQ_CFG=B_channel_smooth --env KVQ_KERNEL=cuda"
EP='"enable_expert_parallel":true'
python3 scripts/calibrate.py --model $M --tag $T --calib math --n 512
python3 scripts/calibrate.py --model $M --tag $T --calib math --n 512 --dp 2 --ep
python3 scripts/compare_scales.py $S/math_per_channel_max_smooth.safetensors $S/math_dp2_ep_per_channel_max_smooth.safetensors q3_dp2_ep
python3 scripts/run_eval.py --model $M --label q3moe_bf16
python3 scripts/run_eval.py --model $M --label q3moe_int8 $ENV --env KVQ_SCALES=$S/math_per_channel_max_smooth.safetensors --llm "{$INT8}"
python3 scripts/run_eval.py --model $M --label q3moe_dp2ep_bf16 --dp 2 --llm "{$EP}"
python3 scripts/run_eval.py --model $M --label q3moe_dp2ep_int8_dp2epscales --dp 2 $ENV \
  --env KVQ_SCALES=$S/math_dp2_ep_per_channel_max_smooth.safetensors --llm "{$EP,$INT8}"
python3 scripts/run_eval.py --model $M --label q3moe_dp2ep_int8_1gpuscales --dp 2 $ENV \
  --env KVQ_SCALES=$S/math_per_channel_max_smooth.safetensors --llm "{$EP,$INT8}"
