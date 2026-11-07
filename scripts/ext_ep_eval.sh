#!/bin/bash
# Extension 3.5(a), DP + EP part 2 (scales from scripts/ext_ep.sh): GSM8K of Qwen1.5-MoE-A2.7B on 1 GPU
# and under DP 2 + EP, and per-layer scale differences (a MoE layer's routing can flip between layouts,
# so K/V of later layers drift; layer 0 comes before any MoE layer).
set -x
M=Qwen/Qwen1.5-MoE-A2.7B-Chat
S=/cache/scales/qwen1.5-moe
INT8='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
ENV="--env KVQ_CFG=B_channel_smooth --env KVQ_KERNEL=cuda"
EP='"enable_expert_parallel":true'
python3 scripts/compare_scales.py $S/math_per_channel_max_smooth.safetensors $S/math_dp2_ep_per_channel_max_smooth.safetensors dp2_ep
python3 scripts/compare_scales.py $S/text_per_channel_max_smooth.safetensors $S/text_dp2_ep_per_channel_max_smooth.safetensors text_dp2_ep
python3 scripts/run_eval.py --model $M --label moe_bf16
python3 scripts/run_eval.py --model $M --label moe_int8 $ENV --env KVQ_SCALES=$S/math_per_channel_max_smooth.safetensors --llm "{$INT8}"
python3 scripts/run_eval.py --model $M --label moe_dp2ep_bf16 --dp 2 --llm "{$EP}"
python3 scripts/run_eval.py --model $M --label moe_dp2ep_int8_dp2epscales --dp 2 $ENV \
  --env KVQ_SCALES=$S/math_dp2_ep_per_channel_max_smooth.safetensors --llm "{$EP,$INT8}"
python3 scripts/run_eval.py --model $M --label moe_dp2ep_int8_1gpuscales --dp 2 $ENV \
  --env KVQ_SCALES=$S/math_per_channel_max_smooth.safetensors --llm "{$EP,$INT8}"
