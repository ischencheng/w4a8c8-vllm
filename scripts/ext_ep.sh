#!/bin/bash
# Extension 3.5(a), distributed: a MoE model under DP attention + expert parallelism (Qwen1.5-MoE-A2.7B,
# 2 GPUs). EP splits the experts; the KV caches are split by DP (each engine its own requests), so the
# DP ranks' stats are combined; an idle DP rank's dummy batches write only padding slots. Single-GPU
# calibration for comparison, math (generated answers) and text (prefill only, the same tokens).
set -x
M=Qwen/Qwen1.5-MoE-A2.7B-Chat
T=qwen1.5-moe
S=/cache/scales/$T
INT8='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
ENV="--env KVQ_CFG=B_channel_smooth --env KVQ_KERNEL=cuda"
EP='"enable_expert_parallel":true'
python3 scripts/calibrate.py --model $M --tag $T --calib math --n 512
python3 scripts/calibrate.py --model $M --tag $T --calib math --n 512 --dp 2 --ep
python3 scripts/compare_scales.py $S/math_per_channel_max_smooth.safetensors $S/math_dp2_ep_per_channel_max_smooth.safetensors dp2_ep
# prefill-only text calibration: the same tokens on 1 GPU and under DP + EP, so the scales should agree
python3 scripts/calibrate.py --model $M --tag $T --calib text --n 256
python3 scripts/calibrate.py --model $M --tag $T --calib text --n 256 --dp 2 --ep
python3 scripts/compare_scales.py $S/text_per_channel_max_smooth.safetensors $S/text_dp2_ep_per_channel_max_smooth.safetensors text_dp2_ep
python3 scripts/run_eval.py --model $M --label moe_dp2ep_bf16 --dp 2 --llm "{$EP}"
python3 scripts/run_eval.py --model $M --label moe_dp2ep_int8_dp2epscales --dp 2 $ENV \
  --env KVQ_SCALES=$S/math_dp2_ep_per_channel_max_smooth.safetensors --llm "{$EP,$INT8}"
python3 scripts/run_eval.py --model $M --label moe_dp2ep_int8_1gpuscales --dp 2 $ENV \
  --env KVQ_SCALES=$S/math_per_channel_max_smooth.safetensors --llm "{$EP,$INT8}"
