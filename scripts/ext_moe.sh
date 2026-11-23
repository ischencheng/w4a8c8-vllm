#!/bin/bash
# MoE W4A8 (W4A8C8 plan step 5, docs/ext/moe-w4a8.md), vLLM 0.33, Qwen3-30B-A3B checkpoints of project 5 under /wq/ckpt
# (read only) and the proxy built here under /cache/ckpt.
#   bash scripts/ext_moe.sh paths
# For every configuration: scripts/probe_moe.py first (MoE method, expert kernel, the activation format it really
# uses: Marlin's input_dtype / Humming's input_quant_mode, the CUDA kernels of an 8-token generation), then, if the
# engine loaded, lm-eval gsm8k 5-shot via eval_wa.py (project 5's protocol). Configurations:
#   W4 g128 (moe_w4a16): Marlin BF16 (default), Marlin + VLLM_MARLIN_INPUT_DTYPE=int8, Humming + int8 inputs
#   W4 channel (moe_w4ch): Marlin BF16 (default), Marlin + int8 inputs, Humming (--quantization humming) + int8 inputs
#   W8A8 (moe_w8a8): Triton INT8 MoE, the INT8 reference
#   proxy: moe_w4ch unpacked into int8 values with a W8A8 config (make_moe_proxy.py), Triton INT8 MoE
# In vLLM 0.33 the WNA16 MoE oracle tries MARLIN, BATCHED_MARLIN, HUMMING in that order, so the Humming input switch
# alone does nothing: Humming has to be picked with moe_backend / --quantization.
# Logs go to files first and are filtered afterwards (a `| head` on a live pipe kills the eval through SIGPIPE).
#   bash scripts/ext_moe.sh full    BF16 (the snapshot on project 5's Volume, read only); g128 W4A8 with Humming on the
#                                   MoE and the dense layers; channelwise W4A8 on Humming with the compressed-tensors
#                                   WNA16 MoE method's `assert strategy == "group"` dropped inside this container only
#                                   (put back right after), to see whether that assert is all that blocks channelwise
#   bash scripts/ext_moe.sh speed   bench_e2e.py (prefill time and TPOT at 1024-token prompts, batch 1 / 16 / 64 / 256):
#                                   BF16, Marlin W4A16, Humming W4A16, Humming W4A8 (MoE + dense), Triton / CUTLASS W8A8
set -x
SUITE=$1
C=/wq/ckpt
HUM_INT8='VLLM_HUMMING_INPUT_QUANT_CONFIG={"dtype":"int8"}'
MAR_INT8=VLLM_MARLIN_INPUT_DTYPE=int8
run() {  # label checkpoint-path llm-json [ENV=value ...]
  local label=$1 ckpt=$2 llm=$3; shift 3
  local envs=()
  for kv in "$@"; do envs+=(--env "$kv"); done
  if ! python3 scripts/probe_moe.py --model $ckpt --label $label --llm "$llm" "${envs[@]}" > $OUT/probe_$label.log 2>&1; then
    echo "PROBE FAILED: $label"
    grep -E "Error|error|assert|Traceback" $OUT/probe_$label.log | grep -v "Processed prompts" | tail -15
    return
  fi
  grep "^\[probe\]" $OUT/probe_$label.log
  env "$@" python3 scripts/eval_wa.py --model $ckpt --label $label --tasks gsm8k --llm "$llm" > $OUT/log_$label.txt 2>&1
  grep -E "MoE backend|Using .*Experts|Humming|\[eval\]|Traceback|Error" $OUT/log_$label.txt | grep -v "Processed prompts" \
    | cut -c1-300 | tail -20
}
if [ "$SUITE" = paths ]; then
  run w4ch $C/moe_w4ch '{}'
  run w4ch_marlin_int8 $C/moe_w4ch '{"moe_backend":"marlin"}' $MAR_INT8
  run w4ch_humming_int8 $C/moe_w4ch '{"quantization":"humming"}' "$HUM_INT8"
  python3 scripts/make_moe_proxy.py --src $C/moe_w4ch --dst /cache/ckpt/moe_w4ch_int8proxy --like $C/moe_w8a8 \
    > $OUT/make_proxy.log 2>&1
  tail -3 $OUT/make_proxy.log
  run w4ch_int8proxy /cache/ckpt/moe_w4ch_int8proxy '{}'
  run w8a8 $C/moe_w8a8 '{}'
  run w4a16 $C/moe_w4a16 '{}'
  run w4a16_marlin_int8 $C/moe_w4a16 '{"moe_backend":"marlin"}' $MAR_INT8
  run w4a16_humming_int8 $C/moe_w4a16 '{"moe_backend":"humming"}' "$HUM_INT8"
fi

BF16=/wq/hf/hub/models--Qwen--Qwen3-30B-A3B/snapshots/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
HUM_ALL='{"moe_backend":"humming","linear_backend":"humming"}'
if [ "$SUITE" = full ]; then
  run bf16 $BF16 '{}'
  run w4a16_humming_int8_all $C/moe_w4a16 "$HUM_ALL" "$HUM_INT8"
  F=$(python3 -c "import vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.\
compressed_tensors_moe_wna16 as m; print(m.__file__)")
  cp $F /tmp/wna16_orig.py
  sed -i 's/assert weight_quant.strategy == "group"/pass  # dropped by ext_moe.sh full, test only/' $F
  grep -n "dropped by ext_moe.sh" $F
  run w4ch_humming_int8_all_noassert $C/moe_w4ch "$HUM_ALL" "$HUM_INT8"
  cp /tmp/wna16_orig.py $F
fi
if [ "$SUITE" = speed ]; then
  bench() {  # label checkpoint llm-json [ENV=value ...]
    local label=$1 ckpt=$2 llm=$3; shift 3
    local envs=()
    for kv in "$@"; do envs+=(--env "$kv"); done
    python3 scripts/bench_e2e.py --model $ckpt --label $label --points "1024:1,16,64,256" --out-len 128 --llm "$llm" \
      "${envs[@]}" > $OUT/bench_$label.log 2>&1 || echo "BENCH FAILED: $label"
    grep -E "^\{|kv_limited|Traceback|Error" $OUT/bench_$label.log | grep -v "Processed prompts" | cut -c1-300 | tail -8
  }
  bench bf16 $BF16 '{}'
  bench w4a16_marlin $C/moe_w4a16 '{}'
  bench w4a16_humming $C/moe_w4a16 "$HUM_ALL"
  bench w4a16_humming_int8_all $C/moe_w4a16 "$HUM_ALL" "$HUM_INT8"
  bench w8a8 $C/moe_w8a8 '{}'
fi
