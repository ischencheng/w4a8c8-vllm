# W4A8C8 on the QDA recipe (rotation R1+R2 + GPTQ hmse clip, per-channel W4, INT8 per-token activations).
# R2 changes V, so C8 is calibrated on this model; the BF16 model's scales are run too, to show the mismatch.
set -x
export KVQ_THINKING=0 KVQ_KERNEL=cuda KVQ_CFG=B_channel_qgroup32
W=/wq/ckpt/qda_w4pc_w4a8
BF=/cache/scales/qwen3-8b/math_per_channel_rope_pair.safetensors
OWN=/cache/scales/qwen3-8b-qda-w4a8/math_per_channel_rope_pair.safetensors
H='"linear_backend": "humming"'
C8='"kv_cache_dtype": "int8_static", "attention_config": {"backend": "CUSTOM"}'
python3 scripts/calibrate.py --model $W --tag qwen3-8b-qda-w4a8 --calib math --n 512 --llm "{$H}"
python3 scripts/compare_scales.py $BF $OWN bf16_vs_qda_w4a8
python3 scripts/eval_wa.py --model $W --label q3_qda_w4a8 --llm "{$H}"
KVQ_SCALES=$OWN python3 scripts/eval_wa.py --model $W --label q3_qda_w4a8c8 --llm "{$H, $C8}"
KVQ_SCALES=$BF python3 scripts/eval_wa.py --model $W --label q3_qda_w4a8c8_bf16scales --llm "{$H, $C8}"
for p in "q3_qda_w4a8 q3_qda_w4a8c8" "q3_qda_w4a8 q3_qda_w4a8c8_bf16scales"; do set -- $p; python3 scripts/flips_wa.py $OUT/$1 $OUT/$2; done
