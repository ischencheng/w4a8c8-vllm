#!/bin/bash
# Extension 3.5(a), distributed: calibration and static scales under pipeline parallelism and data
# parallelism (Qwen2.5-7B, 2 GPUs). Every rank records only what it writes into its own KV cache
# (PP: its stage's layers, DP: its share of the prompts); scales.merge_ranks combines them.
# math calibration generates answers, so the parallel layout changes the tokens too (like TP did);
# text calibration is prefill-only on fixed text, so all layouts see the same tokens and the scales
# should agree up to bf16 noise: that checks the merging itself on the real model.
set -x
S=/cache/scales/qwen2.5-7b
INT8='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
ENV="--env KVQ_CFG=B_channel_smooth --env KVQ_KERNEL=cuda"
python3 scripts/calibrate.py --calib math --n 512 --pp 2
python3 scripts/compare_scales.py $S/math_per_channel_max_smooth.safetensors $S/math_pp2_per_channel_max_smooth.safetensors pp2
python3 scripts/calibrate.py --calib math --n 512 --dp 2
python3 scripts/compare_scales.py $S/math_per_channel_max_smooth.safetensors $S/math_dp2_per_channel_max_smooth.safetensors dp2
for par in "--pp 2" "--dp 2"; do
  python3 scripts/calibrate.py --calib text --n 256 $par
done
python3 scripts/compare_scales.py $S/text_per_channel_max_smooth.safetensors $S/text_pp2_per_channel_max_smooth.safetensors text_pp2
python3 scripts/compare_scales.py $S/text_per_channel_max_smooth.safetensors $S/text_dp2_per_channel_max_smooth.safetensors text_dp2
python3 scripts/run_eval.py --label pp2_bf16 --llm '{"pipeline_parallel_size":2}'
python3 scripts/run_eval.py --label pp2_int8_pp2scales $ENV --env KVQ_SCALES=$S/math_pp2_per_channel_max_smooth.safetensors \
  --llm "{\"pipeline_parallel_size\":2,$INT8}"
python3 scripts/run_eval.py --label dp2_bf16 --dp 2
python3 scripts/run_eval.py --label dp2_int8_dp2scales --dp 2 $ENV --env KVQ_SCALES=$S/math_dp2_per_channel_max_smooth.safetensors \
  --llm "{$INT8}"
