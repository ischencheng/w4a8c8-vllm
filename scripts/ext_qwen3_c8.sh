#!/bin/bash
# C8 on Qwen3-8B (W4A8C8 plan step 2, docs/ext/qwen3-c8.md), vLLM 0.32, non-thinking mode (KVQ_THINKING=0).
#   bash scripts/ext_qwen3_c8.sh <suite>
#   refs     BF16 greedy GSM8K 1319 (also the BF16 baseline) and AIME24 answers, kept in /cache/refs/qwen3-8b
#            as the teacher-forcing references
#   capture  stage-2 capture (GSM8K 200 + AIME24 answers, stats / samples / decode dumps) and analyze_kv.py
#   calib    calibrate.py --calib math (512 GSM8K train questions): every scales variant + the RoPE-pair file
#   longkv   eval_long_kv.py: bf16 prefill of a 32,000-token wikitext-103 document, per-position clip fraction
#            and error of K / V under each scales file
#   errtab   static_error_table.py: attention error on the decode dumps, static scales, A / q per row / q per group
#   nll      short teacher-forced NLL (GSM8K / AIME24 refs): bf16, and on the CUDA kernels pair / max / smooth
#            scales with q per row and per group, default routing and every row on the decode kernel
#   gsm8k    GSM8K 1319 (CUDA graphs) for the configurations named in the arguments (pair_row pair_g32 ...)
# vLLM 0.33 (after merging port/vllm-0.33):
#   calib033 calibrate again under tag qwen3-8b-v033 and compare its files with the 0.32 ones (compare_scales.py)
#   long     32k-token teacher-forced NLL (eval_long_nll.py: 6 wikitext-103 segments + 20 long R1 AIME answers):
#            BF16, pair + q per row, pair + q per 32 channels
#   aime     thinking mode (KVQ_THINKING=1) AIME24 + AIME25, 8 samples (temperature 0.6, top_p 0.95, up to 32k tokens),
#            BF16 and the default int8 (pair + q groups), same seeds
set -x
SUITE=$1
shift
export KVQ_THINKING=0
M=Qwen/Qwen3-8B
T=qwen3-8b
S=/cache/scales/$T
R=/cache/refs/$T
INT8='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
REFS="$R/eval_fa2_gsm8k.jsonl $R/eval_fa2_aime24.jsonl"
# configuration label -> env (scales file, KVQ_CFG)
cfg_env() {
  case $1 in
    pair_row) echo "--env KVQ_SCALES=$S/math_per_channel_rope_pair.safetensors --env KVQ_CFG=B_channel" ;;
    pair_g32) echo "--env KVQ_SCALES=$S/math_per_channel_rope_pair.safetensors --env KVQ_CFG=B_channel_qgroup32" ;;
    max_row) echo "--env KVQ_SCALES=$S/math_per_channel_max.safetensors --env KVQ_CFG=B_channel" ;;
    max_g32) echo "--env KVQ_SCALES=$S/math_per_channel_max.safetensors --env KVQ_CFG=B_channel_qgroup32" ;;
    smooth_row) echo "--env KVQ_SCALES=$S/math_per_channel_max_smooth.safetensors --env KVQ_CFG=B_channel_smooth" ;;
    *) echo "unknown configuration $1" >&2; exit 1 ;;
  esac
}

if [ "$SUITE" = refs ]; then
  python3 scripts/run_eval.py --model $M --label fa2 --task gsm8k --max-tokens 1024
  python3 scripts/run_eval.py --model $M --label fa2 --task aime24 --max-tokens 3584 --max-model-len 4096  # eval_nll runs at 4096
  mkdir -p $R && cp $OUT/eval_fa2_gsm8k.jsonl $OUT/eval_fa2_aime24.jsonl $R/
fi

if [ "$SUITE" = capture ]; then
  # decode dumps (q, used pages, output) of 5 of the 36 layers once a decode step reaches 1536 keys, as for Qwen2.5
  KVQ_DUMP_AT_SEQLEN=1536 KVQ_DUMP_LAYERS=0,9,18,27,35 python3 scripts/capture_kv.py --model $M --tag $T
  python3 scripts/analyze_kv.py --tag $T
fi

if [ "$SUITE" = calib ]; then
  python3 scripts/calibrate.py --model $M --tag $T --calib math --n 512
fi

if [ "$SUITE" = longkv ]; then
  python3 scripts/eval_long_kv.py --model $M --tag $T --calib math
fi

if [ "$SUITE" = errtab ]; then
  python3 scripts/static_error_table.py --tag $T
fi

if [ "$SUITE" = nll ]; then
  python3 scripts/eval_nll.py --model $M --refs $REFS --label fa2
  for c in pair_row pair_g32 max_row max_g32 smooth_row; do
    E="$(cfg_env $c) --env KVQ_KERNEL=cuda"
    python3 scripts/eval_nll.py --model $M --refs $REFS --label $c $E --llm "{$INT8}"
    python3 scripts/eval_nll.py --model $M --refs $REFS --label ${c}_allshort $E --env KVQ_SHORT_Q=1000000 \
      --llm "{$INT8,\"enforce_eager\":true}"
  done
fi

if [ "$SUITE" = gsm8k ]; then
  for c in "$@"; do
    python3 scripts/run_eval.py --model $M --label $c --task gsm8k --max-tokens 1024 $(cfg_env $c) --env KVQ_KERNEL=cuda \
      --llm "{$INT8}"
    python3 scripts/eval_summary.py $R/eval_fa2_gsm8k.jsonl $OUT/eval_${c}_gsm8k.jsonl > $OUT/summary_${c}_gsm8k.json
  done
fi

if [ "$SUITE" = calib033 ]; then
  python3 scripts/calibrate.py --model $M --tag ${T}-v033 --calib math --n 512
  for f in math_per_channel_max math_per_channel_rope_pair; do
    python3 scripts/compare_scales.py $S/$f.safetensors /cache/scales/${T}-v033/$f.safetensors $f
  done
fi

if [ "$SUITE" = long ]; then
  python3 scripts/eval_long_nll.py --model $M --label bf16
  for c in pair_row pair_g32; do
    python3 scripts/eval_long_nll.py --model $M --label $c $(cfg_env $c) --env KVQ_KERNEL=cuda --llm "{$INT8}"
  done
  python3 scripts/eval_long_nll.py --compare bf16 pair_row pair_g32
fi

if [ "$SUITE" = aime ]; then   # aime bf16|int8 [tasks]: one container each; one task takes ~92 min on an A100, so two
  export KVQ_THINKING=1        # tasks in one container run into modal_app's 10500 s limit
  for task in ${2:-aime24 aime25}; do
    if [ "$1" = bf16 ]; then
      python3 scripts/run_eval.py --model $M --label bf16_think --task $task --temperature 0.6 --samples 8 \
        --max-tokens 32768 --max-model-len 34816
    else
      python3 scripts/run_eval.py --model $M --label pair_g32_think --task $task --temperature 0.6 --samples 8 \
        --max-tokens 32768 --max-model-len 34816 $(cfg_env pair_g32) --env KVQ_KERNEL=cuda --llm "{$INT8}"
    fi
  done
fi
