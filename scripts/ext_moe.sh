#!/bin/bash
# MoE W4A8 (W4A8C8 plan step 5, docs/ext/moe-w4a8.md), vLLM 0.33, Qwen3-30B-A3B checkpoints of project 5 under /wq/ckpt.
#   bash scripts/ext_moe.sh paths
#   accuracy (lm-eval gsm8k 5-shot via eval_wa.py, project 5's protocol) of the upstream W4A8-INT8 MoE paths on the same
#   W4 g128 weights (moe_w4a16): BF16 activations (default), Humming with INT8 inputs (VLLM_HUMMING_INPUT_QUANT_CONFIG),
#   Marlin with INT8 inputs (VLLM_MARLIN_INPUT_DTYPE); and W8A8 (Triton INT8 MoE) as the reference. The vLLM log of each
#   run is kept so the kernel and the input format it actually used can be checked.
set -x
SUITE=$1
C=/wq/ckpt
run() {  # label checkpoint llm-json [env...]
  local label=$1 ckpt=$2 llm=$3; shift 3
  env "$@" python3 scripts/eval_wa.py --model $C/$ckpt --label $label --tasks gsm8k --llm "$llm" 2>&1 | tee $OUT/log_$label.txt \
    | grep -E "MoE backend|Humming|Marlin|input|gsm8k|Traceback|Error" | grep -v "^INFO.*Loading" | head -40
}
if [ "$SUITE" = paths ]; then
  run w4a16 moe_w4a16 '{}'
  run w4a16_humming_int8 moe_w4a16 '{}' VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8"}'
  run w4a16_marlin_int8 moe_w4a16 '{"moe_backend":"marlin"}' VLLM_MARLIN_INPUT_DTYPE=int8
  run w8a8 moe_w8a8 '{}'
fi
