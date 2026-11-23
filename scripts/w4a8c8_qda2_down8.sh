# Fallback tier on QDA's round-2 recipe: down_proj INT8 W8A8 (CUTLASS), every other Linear W4A8 (Humming).
set -x
export KVQ_THINKING=0 KVQ_KERNEL=cuda KVQ_CFG=B_channel_qgroup32
W=/wq/ckpt/qda2_w4pc_down8_w4a8
K='"kernel_config": {"linear_backend_per_quant": {"mixed_precision": "humming"}}'
C8='"kv_cache_dtype": "int8_static", "attention_config": {"backend": "CUSTOM"}'
OWN=/cache/scales/qwen3-8b-qda2-w4a8/math_per_channel_rope_pair.safetensors
python3 scripts/probe_wa.py --model $W --label qda2_down8 --llm "{$K}"
python3 scripts/eval_wa.py --model $W --label q3_qda2_down8_w4a8 --llm "{$K}"
KVQ_SCALES=$OWN python3 scripts/eval_wa.py --model $W --label q3_qda2_down8_w4a8c8 --llm "{$K, $C8}"
python3 scripts/flips_wa.py $OUT/q3_qda2_down8_w4a8 $OUT/q3_qda2_down8_w4a8c8
