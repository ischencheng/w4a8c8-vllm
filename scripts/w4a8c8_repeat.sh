# Noise floor for the final W4A8C8: the same configuration three more times (TP1, gsm8k only), and BF16 once more.
# Humming's W4A8 GEMM is not batch-invariant (docs/LOG.md step 19), so runs differ in which questions they get right;
# the flips between repeats of one configuration are the floor that a comparison between configurations must clear.
set -x
export KVQ_THINKING=0 KVQ_KERNEL=cuda KVQ_CFG=B_channel_qgroup32
W=/wq/ckpt/qda2_w4pc_down8_w4a8
K='"kernel_config": {"linear_backend_per_quant": {"mixed_precision": "humming"}}'
C8='"kv_cache_dtype": "int8_static", "attention_config": {"backend": "CUSTOM"}'
OWN=/cache/scales/qwen3-8b-qda2-w4a8/math_per_channel_rope_pair.safetensors
for r in 1 2 3; do
  KVQ_SCALES=$OWN python3 scripts/eval_wa.py --model $W --label q3_final_w4a8c8_r$r --tasks gsm8k --llm "{$K, $C8}"
done
python3 scripts/eval_wa.py --model Qwen/Qwen3-8B --label q3_bf16_r1 --tasks gsm8k --llm '{}'
for p in "q3_final_w4a8c8_r1 q3_final_w4a8c8_r2" "q3_final_w4a8c8_r1 q3_final_w4a8c8_r3" "q3_final_w4a8c8_r2 q3_final_w4a8c8_r3"; do
  set -- $p; python3 scripts/flips_wa.py $OUT/$1 $OUT/$2
done
for r in 1 2 3; do python3 scripts/flips_wa.py $OUT/q3_bf16_r1 $OUT/q3_final_w4a8c8_r$r; done
