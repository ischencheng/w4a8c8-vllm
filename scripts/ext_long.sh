#!/bin/bash
# Long-context loss of the final W4A8C8 configurations: 32k-token teacher-forced NLL by position (eval_long_nll.py, the
# 26 documents of 41-v033-long: 6 wikitext-103 segments + 20 long R1 AIME answers, 712k tokens), vLLM 0.33, A100-80GB.
# Until now only Qwen3-8B C8 with BF16 weights had been measured at 32k (41-v033-long, docs/ext/qwen3-c8.md).
#   bash scripts/ext_long.sh dense   A100-80GB:1. Qwen3-8B: BF16, BF16 + C8, W4A8 (QDA round 2, the final dense
#                                    checkpoint of project 5), W4A8C8 (its recalibrated scales)
#   bash scripts/ext_long.sh moe30   A100-80GB:1. Qwen3-30B-A3B: BF16, BF16 + C8, whole-model W4A8 (QDA round 1 a8attn
#                                    variant of 46-v033-accqda), W4A8C8
#   bash scripts/ext_long.sh q235    A100-80GB:2, TP2. Qwen3-235B-A22B: W4A8 and W4A8C8 (the 49-235b variant and TP2
#                                    scales). Its BF16 needs 8 GPUs (over the $10/h cap), so only C8 on top of W4A8 here.
set -x
SUITE=$1
export KVQ_THINKING=0
C8='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
KV="--env KVQ_CFG=B_channel_qgroup32 --env KVQ_KERNEL=cuda"
HUM_INT8='VLLM_HUMMING_INPUT_QUANT_CONFIG={"dtype":"int8"}'
HUM='"moe_backend":"humming","linear_backend":"humming"'
nll() {  # label model args...
  local label=$1 model=$2; shift 2
  python3 scripts/eval_long_nll.py --model $model --label $label "$@" > $OUT/log_$label.txt 2>&1 || echo "NLL FAILED: $label"
  grep -E "^\{\"label\"|Traceback|Error" $OUT/log_$label.txt | grep -v "Processed prompts" | cut -c1-300 | tail -4
}
drop_assert() {
  F=$(python3 -c "import vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.\
compressed_tensors_moe_wna16 as m; print(m.__file__)")
  sed -i 's/assert weight_quant.strategy == "group"/pass  # dropped by ext_long.sh, test only/' $F
  grep -c "dropped by ext_long.sh" $F
}
if [ "$SUITE" = dense ]; then
  M=Qwen/Qwen3-8B
  Q=/wq/ckpt/qda2_w4pc_down8_w4a8
  KC='"kernel_config":{"linear_backend_per_quant":{"mixed_precision":"humming"}}'
  nll bf16 $M
  nll bf16_c8 $M --env KVQ_SCALES=/cache/scales/qwen3-8b/math_per_channel_rope_pair.safetensors $KV --llm "{$C8}"
  nll w4a8 $Q --llm "{$KC}"
  nll w4a8_c8 $Q --env KVQ_SCALES=/cache/scales/qwen3-8b-qda2-w4a8/math_per_channel_rope_pair.safetensors $KV \
    --llm "{$KC,$C8}"
  python3 scripts/eval_long_nll.py --compare bf16 bf16_c8 w4a8 w4a8_c8 > $OUT/compare.txt 2>&1; tail -40 $OUT/compare.txt
fi
if [ "$SUITE" = moe30 ]; then
  M=/wq/hf/hub/models--Qwen--Qwen3-30B-A3B/snapshots/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
  Q=/cache/ckpt/moe_qda1_w4pc_a8attn
  drop_assert
  nll bf16 $M
  nll bf16_c8 $M --env KVQ_SCALES=/cache/scales/qwen3-30b-a3b/math_per_channel_rope_pair.safetensors $KV --llm "{$C8}"
  nll w4a8 $Q --env "$HUM_INT8" --llm "{$HUM}"
  nll w4a8_c8 $Q --env "$HUM_INT8" \
    --env KVQ_SCALES=/cache/scales/qwen3-30b-a3b-moe_qda1_w4pc-a8/math_per_channel_rope_pair.safetensors $KV \
    --llm "{$HUM,$C8}"
  python3 scripts/eval_long_nll.py --compare bf16 bf16_c8 w4a8 w4a8_c8 > $OUT/compare.txt 2>&1; tail -40 $OUT/compare.txt
fi
if [ "$SUITE" = q235 ]; then
  Q=/cache/ckpt/moe235_qda1_w4pc_a8attn
  TP='"tensor_parallel_size":2'
  drop_assert
  nll w4a8 $Q --env "$HUM_INT8" --llm "{$HUM,$TP}"
  nll w4a8_c8 $Q --env "$HUM_INT8" \
    --env KVQ_SCALES=/cache/scales/qwen3-235b-a22b-moe235_qda1_w4pc-a8/math_tp2_per_channel_rope_pair.safetensors $KV \
    --llm "{$HUM,$TP,$C8}"
  python3 scripts/eval_long_nll.py --compare w4a8 w4a8_c8 > $OUT/compare.txt 2>&1; tail -40 $OUT/compare.txt
fi
