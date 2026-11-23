# Step 6, dense part: the final W4A8C8 under tensor parallelism 2 (per-channel W4 and W8A8 shards on Humming /
# CUTLASS, C8 scales sharded per rank by kvq.scales.for_layer), compared question by question with TP1 (run 48).
set -x
export KVQ_THINKING=0 KVQ_KERNEL=cuda KVQ_CFG=B_channel_qgroup32
W=/wq/ckpt/qda2_w4pc_down8_w4a8
K='"kernel_config": {"linear_backend_per_quant": {"mixed_precision": "humming"}}'
C8='"kv_cache_dtype": "int8_static", "attention_config": {"backend": "CUSTOM"}'
OWN=/cache/scales/qwen3-8b-qda2-w4a8/math_per_channel_rope_pair.safetensors
TP='"tensor_parallel_size": 2'
python3 scripts/eval_wa.py --model $W --label q3_final_w4a8_tp2 --tasks gsm8k,wikitext --llm "{$K, $TP}"
KVQ_SCALES=$OWN python3 scripts/eval_wa.py --model $W --label q3_final_w4a8c8_tp2 --tasks gsm8k,wikitext --llm "{$K, $C8, $TP}"
python3 scripts/flips_wa.py $OUT/q3_final_w4a8_tp2 $OUT/q3_final_w4a8c8_tp2
