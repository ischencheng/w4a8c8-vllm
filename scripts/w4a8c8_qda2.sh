# W4A8C8 on QDA's second-round recipe (rotate R1+R2, in-solve row-scale GPTQ, scale_kd; pure per-channel W4).
set -x
export KVQ_THINKING=0 KVQ_KERNEL=cuda KVQ_CFG=B_channel_qgroup32
W=/wq/ckpt/qda2_w4pc_w4a8
H='"linear_backend": "humming"'
C8='"kv_cache_dtype": "int8_static", "attention_config": {"backend": "CUSTOM"}'
OWN=/cache/scales/qwen3-8b-qda2-w4a8/math_per_channel_rope_pair.safetensors
python3 scripts/probe_wa.py --model $W --label qda2 --llm "{$H}"
python3 scripts/calibrate.py --model $W --tag qwen3-8b-qda2-w4a8 --calib math --n 512 --llm "{$H}"
python3 scripts/eval_wa.py --model $W --label q3_qda2_w4a8 --llm "{$H}"
KVQ_SCALES=$OWN python3 scripts/eval_wa.py --model $W --label q3_qda2_w4a8c8 --llm "{$H, $C8}"
python3 scripts/flips_wa.py $OUT/q3_qda2_w4a8 $OUT/q3_qda2_w4a8c8
