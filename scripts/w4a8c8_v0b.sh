set -x
export KVQ_THINKING=0 KVQ_KERNEL=cuda KVQ_CFG=B_channel_qgroup32
W=/wq/ckpt/w4a8ch_sq0.3_pack
BF=/cache/scales/qwen3-8b/math_per_channel_rope_pair.safetensors
OWN=/cache/scales/qwen3-8b-w4a8ch-v0/math_per_channel_rope_pair.safetensors
python3 scripts/calibrate.py --model $W --tag qwen3-8b-w4a8ch-v0 --calib math --n 512 --llm '{"linear_backend": "humming"}'
python3 scripts/compare_scales.py $BF $OWN bf16_vs_w4a8ch
C8='"kv_cache_dtype": "int8_static", "attention_config": {"backend": "CUSTOM"}'
python3 scripts/eval_wa.py --model Qwen/Qwen3-8B --label q3_bf16 --llm '{}'
KVQ_SCALES=$BF python3 scripts/eval_wa.py --model Qwen/Qwen3-8B --label q3_c8 --llm "{$C8}"
python3 scripts/eval_wa.py --model $W --label q3_w4a8 --llm '{"linear_backend": "humming"}'
KVQ_SCALES=$BF python3 scripts/eval_wa.py --model $W --label q3_w4a8c8_bf16scales --llm "{\"linear_backend\": \"humming\", $C8}"
KVQ_SCALES=$OWN python3 scripts/eval_wa.py --model $W --label q3_w4a8c8_ownscales --llm "{\"linear_backend\": \"humming\", $C8}"
for p in "q3_bf16 q3_c8" "q3_w4a8 q3_w4a8c8_bf16scales" "q3_w4a8 q3_w4a8c8_ownscales" "q3_w4a8c8_bf16scales q3_w4a8c8_ownscales"; do set -- $p; python3 scripts/flips_wa.py $OUT/$1 $OUT/$2; done
