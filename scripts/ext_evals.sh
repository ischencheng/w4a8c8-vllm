#!/bin/bash
# Course stage 8 accuracy: bf16 baseline vs the final int8 configuration (static per-channel max scales
# with smoothing, CUDA kernels, CUDA graphs on) on HumanEval, MMLU and GPQA (Qwen2.5-7B-Instruct) and on
# AIME24 / AIME25 (DeepSeek-R1-Distill-Qwen-7B, 8 samples per problem at temperature 0.6).
#   bash scripts/ext_evals.sh <bf16|int8> <qwen|r1|all>      SMOKE=1 for a few rows of each
# "int8" here is pinned to the smooth-K scales these results were measured with (the default then); the
# RoPE-pair suites below and scripts/ext_default_validate.sh run the current default.
#   bash scripts/ext_evals.sh - nll   teacher-forced NLL of the bf16 R1 AIME answers (first sample per problem)
#                                     under bf16 and int8, after the bf16 r1 run saved them to /cache/refs
set -x
ARM=$1
SUITE=${2:-all}
INT8='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
arm_args() {  # $1 = scales file
  if [ "$ARM" = int8 ]; then
    echo "--env KVQ_SCALES=$1 --env KVQ_KERNEL=cuda --env KVQ_CFG=B_channel_smooth"
  fi
}
llm_arg() { if [ "$ARM" = int8 ]; then echo "{$INT8}"; else echo "{}"; fi; }
if [ -n "$SMOKE" ]; then NH="--n 16"; NG="--n 8"; NM="--n 64"; NA="--n 2"; K=2; LONG=4096; else K=8; LONG=32768; fi

if [ "$SUITE" = qwen ] || [ "$SUITE" = all ]; then
  S=/cache/scales/qwen2.5-7b/math_per_channel_max_smooth.safetensors
  python3 scripts/run_eval.py --label qwen_$ARM --task humaneval --max-tokens 1024 $NH $(arm_args $S) --llm "$(llm_arg)"
  python3 scripts/run_eval.py --label qwen_$ARM --task gpqa --max-tokens 2048 $NG $(arm_args $S) --llm "$(llm_arg)"
  python3 scripts/run_eval.py --label qwen_$ARM --task mmlu --max-tokens 1024 $NM $(arm_args $S) --llm "$(llm_arg)"
fi

# Noise scale of the greedy comparisons: GPQA with 8 samples per question (temperature 0.6), and on the
# bf16 arm the same three tasks again with the prompts shuffled (same inputs, different batches).
if [ "$SUITE" = qwen2 ]; then
  S=/cache/scales/qwen2.5-7b/math_per_channel_max_smooth.safetensors
  python3 scripts/run_eval.py --label qwen_${ARM}_k8 --task gpqa --max-tokens 2048 --temperature 0.6 --samples 8 \
    $(arm_args $S) --llm "$(llm_arg)"
  if [ "$ARM" = bf16 ]; then
    for task in humaneval gpqa mmlu; do
      python3 scripts/run_eval.py --label qwen_bf16_reorder --task $task --max-tokens $([ $task = gpqa ] && echo 2048 || echo 1024) \
        --order-seed 1
    done
  fi
fi

if [ "$SUITE" = r1 ] || [ "$SUITE" = all ]; then
  M=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
  T=r1-distill-qwen-7b
  S=/cache/scales/$T/math_per_channel_max_smooth.safetensors
  if [ "$ARM" = int8 ] && [ ! -f "$S" ]; then  # same recipe as Qwen: 512 GSM8K train questions, max scales
    python3 scripts/calibrate.py --model $M --tag $T --calib math
  fi
  for task in aime24 aime25; do
    python3 scripts/run_eval.py --model $M --label r1_$ARM --task $task --temperature 0.6 --samples $K \
      --max-tokens $LONG --max-model-len $((LONG + 2048)) $NA $(arm_args $S) --llm "$(llm_arg)"
  done
  if [ "$ARM" = bf16 ] && [ -z "$SMOKE" ]; then
    mkdir -p /cache/refs/$T && cp $OUT/eval_r1_bf16_aime2*.jsonl /cache/refs/$T/
  fi
fi

# RoPE-pair scales (scripts/eval_long_kv.py): K channel i and its RoPE partner i +- D/2 share the bound
# sqrt(m_i^2 + m_j^2) of the short calibration's |K| max, no smooth-K. Same AIME runs as above.
if [ "$SUITE" = r1pair ]; then
  M=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
  T=r1-distill-qwen-7b
  S=/cache/scales/$T/math_per_channel_rope_pair.safetensors
  [ -f "$S" ] || python3 scripts/eval_long_kv.py --model $M --tag $T
  for task in aime24 aime25; do
    python3 scripts/run_eval.py --model $M --label r1_int8_pair --task $task --temperature 0.6 --samples $K \
      --max-tokens $LONG --max-model-len $((LONG + 2048)) $NA --env KVQ_SCALES=$S --env KVQ_KERNEL=cuda \
      --env KVQ_CFG=B_channel --llm "{$INT8}"
  done
fi

# Short contexts with the RoPE-pair scales on Qwen2.5-7B: GSM8K and the teacher-forced NLL of the final runs.
if [ "$SUITE" = qwenpair ]; then
  S=/cache/scales/qwen2.5-7b/math_per_channel_rope_pair.safetensors
  R=/cache/refs/qwen2.5-7b
  P="--env KVQ_SCALES=$S --env KVQ_KERNEL=cuda --env KVQ_CFG=B_channel"
  python3 scripts/run_eval.py --label qwen_int8_pair --task gsm8k --max-tokens 1024 $P --llm "{$INT8}"
  python3 scripts/eval_nll.py --refs $R/eval_fa2_gsm8k.jsonl $R/eval_fa2_aime24.jsonl --label qwen_int8_pair $P \
    --llm "{$INT8}"
fi

# 8 more samples per AIME problem (seeds 1000..1007) for bf16 and the RoPE-pair int8, same settings.
if [ "$SUITE" = r1more ]; then
  M=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
  T=r1-distill-qwen-7b
  if [ "$ARM" = int8 ]; then
    A="--env KVQ_SCALES=/cache/scales/$T/math_per_channel_rope_pair.safetensors --env KVQ_KERNEL=cuda --env KVQ_CFG=B_channel"
    LB=r1_int8_pair_s1000
  else
    A=""; LB=r1_bf16_s1000
  fi
  for task in aime24 aime25; do
    python3 scripts/run_eval.py --model $M --label $LB --task $task --temperature 0.6 --samples 8 --sample-seed 1000 \
      --max-tokens 32768 --max-model-len 34816 $A --llm "$(llm_arg)"
  done
fi

if [ "$SUITE" = nll ]; then
  M=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
  T=r1-distill-qwen-7b
  S=/cache/scales/$T/math_per_channel_max_smooth.safetensors
  REFS="/cache/refs/$T/eval_r1_bf16_aime24.jsonl /cache/refs/$T/eval_r1_bf16_aime25.jsonl"
  L='"max_model_len":34816,"max_num_batched_tokens":4096'
  python3 scripts/eval_nll.py --model $M --refs $REFS --first-sample --label r1_bf16 --llm "{$L}"
  python3 scripts/eval_nll.py --model $M --refs $REFS --first-sample --label r1_int8 $(ARM=int8 arm_args $S) \
    --llm "{$INT8,$L}"
  python3 scripts/eval_nll.py --model $M --refs $REFS --first-sample --label r1_int8_pair \
    --env KVQ_SCALES=/cache/scales/$T/math_per_channel_rope_pair.safetensors --env KVQ_KERNEL=cuda --env KVQ_CFG=B_channel \
    --llm "{$INT8,$L}"
fi
