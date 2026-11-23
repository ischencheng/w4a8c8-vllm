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
#   bash scripts/ext_moe.sh acc4    (after 43-v033-moe3 showed the attention projections stayed W4A16 on Humming)
#                                   whole-model channelwise W4A8: make_moe_a8attn.py declares the attention projections
#                                   W4A8 (WNA8Int on Humming), the experts get INT8 inputs from the Humming env; C8 scales
#                                   calibrated on BF16 and on that served model; gsm8k with per-question results for
#                                   BF16, g128 W4A16, g128 W4A8 (MoE only), channel W4A8 (MoE only), channel W4A8 (whole),
#                                   BF16 + C8, channel W4A8 (whole) + C8; paired flips (flips_wa.py)
#   bash scripts/ext_moe.sh speed4  the speed table again, two interleaved rounds, plus channel Humming W4A16, the
#                                   whole-model channel W4A8 and it + C8 (run after acc4: needs its scales)
#   bash scripts/ext_moe.sh accqda [src]  acc4's procedure on another channelwise W4 checkpoint (default the QDA round-1
#                                   build of the project 5 session, /wq/ckpt/moe_qda1_w4pc): config-only W4A8 attention
#                                   variant, C8 scales calibrated on it, gsm8k with per-question results. Its whole-model
#                                   W4A8 and W4A8C8 twice each (W4 runs move by up to 1.5 points between identical
#                                   runs, 44-v033-moe4), the GPTQ W4A8C8 once more, Marlin W4A16 of it once
#   bash scripts/ext_moe.sh prof    where an engine step's time goes (profile_moe.py: prefill steps and 12 decode steps
#                                   of 64 x 1024-token prompts; profile_moe_analyze.py): BF16, Humming W4A16 (g128),
#                                   Humming W4A8 MoE only (g128), whole-model channel W4A8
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

# --- whole-model W4A8 and C8 (acc4 / speed4)
A8=/cache/ckpt/moe_w4ch_a8attn
SC=/cache/scales
C8LLM='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
HUM_ALL_C8='{"moe_backend":"humming","linear_backend":"humming",'"$C8LLM"'}'
c8env() { echo "KVQ_SCALES=$SC/$1/math_per_channel_rope_pair.safetensors KVQ_CFG=B_channel_qgroup32 KVQ_KERNEL=cuda"; }
drop_assert() {  # channelwise weights on the compressed-tensors WNA16 MoE method's Humming path (test only)
  F=$(python3 -c "import vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.\
compressed_tensors_moe_wna16 as m; print(m.__file__)")
  cp $F /tmp/wna16_orig.py
  sed -i 's/assert weight_quant.strategy == "group"/pass  # dropped by ext_moe.sh, test only/' $F
  grep -c "dropped by ext_moe.sh" $F
}
restore_assert() { cp /tmp/wna16_orig.py $F; grep -c "dropped by ext_moe.sh" $F; }
make_a8() {
  [ -f $A8/DONE ] || python3 scripts/make_moe_a8attn.py --src $C/moe_w4ch --dst $A8 > $OUT/make_a8attn.log 2>&1
  tail -1 $OUT/make_a8attn.log 2>/dev/null
}
if [ "$SUITE" = acc4 ]; then
  export KVQ_THINKING=0     # calibration prompts through the chat template, non-thinking as for Qwen3-8B
  drop_assert; make_a8
  python3 scripts/calibrate.py --model $BF16 --tag qwen3-30b-a3b --calib math --n 512 > $OUT/calib_bf16.log 2>&1 \
    || echo "CALIB FAILED: bf16"
  env "$HUM_INT8" python3 scripts/calibrate.py --model $A8 --tag qwen3-30b-a3b-w4ch-a8 --calib math --n 512 \
    --llm "$HUM_ALL" > $OUT/calib_a8.log 2>&1 || echo "CALIB FAILED: a8"
  grep -hE "^\[calib|wrote|tokens" $OUT/calib_bf16.log $OUT/calib_a8.log | tail -8
  for f in math_per_channel_rope_pair math_per_channel_max; do
    python3 scripts/compare_scales.py $SC/qwen3-30b-a3b/$f.safetensors $SC/qwen3-30b-a3b-w4ch-a8/$f.safetensors $f
  done
  mkdir -p $OUT/scales && cp -r $SC/qwen3-30b-a3b $SC/qwen3-30b-a3b-w4ch-a8 $OUT/scales/
  run bf16 $BF16 '{}'
  run w4a16 $C/moe_w4a16 '{}'
  run w4a16_humming_int8 $C/moe_w4a16 "$HUM_ALL" "$HUM_INT8"
  run w4ch_humming_int8 $C/moe_w4ch "$HUM_ALL" "$HUM_INT8"
  run w4ch_a8 $A8 "$HUM_ALL" "$HUM_INT8"
  run bf16_c8 $BF16 "{$C8LLM}" $(c8env qwen3-30b-a3b)
  run w4ch_a8_c8 $A8 "$HUM_ALL_C8" "$HUM_INT8" $(c8env qwen3-30b-a3b-w4ch-a8)
  restore_assert
  for p in "bf16 w4a16" "bf16 w4a16_humming_int8" "w4a16 w4a16_humming_int8" "w4ch_humming_int8 w4ch_a8" "bf16 w4ch_a8" \
           "bf16 bf16_c8" "w4ch_a8 w4ch_a8_c8" "bf16 w4ch_a8_c8"; do
    set -- $p
    echo "[flips] $1 -> $2: $(python3 scripts/flips_wa.py $OUT/$1 $OUT/$2)"
  done
fi
if [ "$SUITE" = speed4 ]; then
  drop_assert; make_a8
  bench() {  # label checkpoint llm-json [ENV=value ...]
    local label=$1 ckpt=$2 llm=$3; shift 3
    local envs=()
    for kv in "$@"; do envs+=(--env "$kv"); done
    python3 scripts/bench_e2e.py --model $ckpt --label $label --points "1024:1,16,64,256" --out-len 128 --llm "$llm" \
      "${envs[@]}" > $OUT/bench_$label.log 2>&1 || echo "BENCH FAILED: $label"
    grep -E "^\{|Traceback|Error" $OUT/bench_$label.log | grep -v "Processed prompts" | cut -c1-300 | tail -8
  }
  for r in 1 2; do
    bench bf16_r$r $BF16 '{}'
    bench w4a16_marlin_r$r $C/moe_w4a16 '{}'
    bench w4a16_humming_r$r $C/moe_w4a16 "$HUM_ALL"
    bench w4a16_humming_int8_r$r $C/moe_w4a16 "$HUM_ALL" "$HUM_INT8"
    bench w4ch_humming_r$r $C/moe_w4ch "$HUM_ALL"
    bench w4ch_a8_r$r $A8 "$HUM_ALL" "$HUM_INT8"
    bench w4ch_a8_c8_r$r $A8 "$HUM_ALL_C8" "$HUM_INT8" $(c8env qwen3-30b-a3b-w4ch-a8)
  done
  restore_assert
fi

if [ "$SUITE" = prof ]; then
  drop_assert; make_a8
  prof() {  # label checkpoint llm-json [ENV=value ...]
    local label=$1 ckpt=$2 llm=$3; shift 3
    local envs=()
    for kv in "$@"; do envs+=(--env "$kv"); done
    python3 scripts/profile_moe.py --model $ckpt --label $label --llm "$llm" \
      "${envs[@]}" > $OUT/prof_$label.log 2>&1 || echo "PROFILE FAILED: $label"
    grep -E "^\[profile_moe\]|Traceback|Error" $OUT/prof_$label.log | cut -c1-400 | tail -4
  }
  prof bf16 $BF16 '{}'
  prof w4a16_humming $C/moe_w4a16 "$HUM_ALL"
  prof w4a16_humming_int8 $C/moe_w4a16 "$HUM_ALL" "$HUM_INT8"
  prof w4ch_a8 $A8 "$HUM_ALL" "$HUM_INT8"
  restore_assert
  python3 scripts/profile_moe_analyze.py $OUT --json $OUT/profile_moe_summary.json > $OUT/profile_moe_summary.txt
  grep -E "^== |by_category|kernel_sum|gpu_busy|\"steps\"" -A0 $OUT/profile_moe_summary.txt | head -60
fi

if [ "$SUITE" = accqda ]; then
  export KVQ_THINKING=0
  SRC=${2:-/wq/ckpt/moe_qda1_w4pc}
  NAME=$(basename $SRC)
  QA8=/cache/ckpt/${NAME}_a8attn
  TAG=qwen3-30b-a3b-${NAME}-a8
  [ -f $SRC/config.json ] || { echo "MISSING: $SRC"; exit 1; }
  drop_assert
  python3 scripts/make_moe_a8attn.py --src $SRC --dst $QA8 > $OUT/make_a8attn.log 2>&1 || echo "VARIANT FAILED"
  tail -1 $OUT/make_a8attn.log
  env "$HUM_INT8" python3 scripts/calibrate.py --model $QA8 --tag $TAG --calib math --n 512 --llm "$HUM_ALL" \
    > $OUT/calib.log 2>&1 || echo "CALIB FAILED"
  for f in math_per_channel_rope_pair math_per_channel_max; do
    python3 scripts/compare_scales.py $SC/qwen3-30b-a3b/$f.safetensors $SC/$TAG/$f.safetensors $f
  done
  mkdir -p $OUT/scales && cp -r $SC/$TAG $OUT/scales/
  run qda_w4a16 $SRC '{}'
  run qda_a8_r1 $QA8 "$HUM_ALL" "$HUM_INT8"
  run qda_a8c8_r1 $QA8 "$HUM_ALL_C8" "$HUM_INT8" $(c8env $TAG)
  # the GPTQ repeat only with the round-1 checkpoint (46-v033-accqda); a later checkpoint is compared with those runs
  [ "$SRC" = /wq/ckpt/moe_qda1_w4pc ] && run gptq_a8c8_r2 $A8 "$HUM_ALL_C8" "$HUM_INT8" $(c8env qwen3-30b-a3b-w4ch-a8)
  run qda_a8_r2 $QA8 "$HUM_ALL" "$HUM_INT8"
  run qda_a8c8_r2 $QA8 "$HUM_ALL_C8" "$HUM_INT8" $(c8env $TAG)
  restore_assert
  for p in "qda_a8_r1 qda_a8_r2" "qda_a8c8_r1 qda_a8c8_r2" "qda_a8_r1 qda_a8c8_r1" "qda_w4a16 qda_a8_r1"; do
    set -- $p
    echo "[flips] $1 -> $2: $(python3 scripts/flips_wa.py $OUT/$1 $OUT/$2)"
  done
fi
