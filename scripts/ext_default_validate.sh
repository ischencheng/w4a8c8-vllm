#!/bin/bash
# Re-validation of the default int8 configuration (scripts/kvq_env.sh: RoPE-pair K scales; results/26-default-*
# ran it with KVQ_CFG=B_channel, before q groups) on the merged kernels, next to the earlier smooth-K default.
#   bash scripts/ext_default_validate.sh <suite>
#   acc    Qwen2.5-7B GSM8K 1319 + teacher-forced NLL (GSM8K / AIME24 refs), pair and smooth-K;
#          then HumanEval, MMLU and GPQA (8 samples) with pair
#   long   Qwen2.5-7B teacher-forced NLL along 32k-token sequences: bf16, smooth-K, pair; then
#          pure-decode TPOT at 4k x 128 (FA2 bf16, smooth-K, pair, interleaved, 3 repeats each)
#   r1     DeepSeek-R1-Distill-Qwen-7B AIME24 / AIME25, 8 samples (seeds 0..7), pair
#   longx  the long-sequence NLL of pair with the prefill kernel's fp16 QK (KVQ_PREFILL_QK=f16), against the
#          long suite's bf16 run (copied from /cache/refs/long-nll)
#   nllx   where pair's short-context NLL goes: pair and smooth-K with the prefill kernel's fp16 QK
#          (KVQ_PREFILL_QK=f16) and with every row on the INT8 decode kernel (KVQ_SHORT_Q=1000000)
set -x
SUITE=$1
source scripts/kvq_env.sh                 # S, CFG, OURS, INT8: the default (pair)
PAIR="$OURS"
SMOOTH=$(KVQ_VARIANT=smooth bash -c 'source scripts/kvq_env.sh; echo $OURS')
R=/cache/refs/qwen2.5-7b
REFS="$R/eval_fa2_gsm8k.jsonl $R/eval_fa2_aime24.jsonl"

if [ "$SUITE" = acc ]; then
  for v in pair smooth; do
    A=$([ $v = pair ] && echo "$PAIR" || echo "$SMOOTH")
    python3 scripts/run_eval.py --label qwen_$v --task gsm8k --max-tokens 1024 $A --llm "{$INT8}"
    python3 scripts/compare_runs.py $R/eval_fa2_gsm8k.jsonl $OUT/eval_qwen_${v}_gsm8k.jsonl > $OUT/compare_fa2_qwen_${v}_gsm8k.json
    python3 scripts/eval_nll.py --refs $REFS --label qwen_$v $A --llm "{$INT8}"
  done
  python3 scripts/eval_nll.py --refs $REFS --label fa2
  python3 scripts/run_eval.py --label qwen_pair --task humaneval --max-tokens 1024 $PAIR --llm "{$INT8}"
  python3 scripts/run_eval.py --label qwen_pair --task mmlu --max-tokens 1024 $PAIR --llm "{$INT8}"
  python3 scripts/run_eval.py --label qwen_pair_k8 --task gpqa --max-tokens 2048 --temperature 0.6 --samples 8 \
    $PAIR --llm "{$INT8}"
fi

if [ "$SUITE" = long ]; then
  python3 scripts/eval_long_nll.py --label bf16
  python3 scripts/eval_long_nll.py --label smooth $SMOOTH --llm "{$INT8}"
  python3 scripts/eval_long_nll.py --label pair $PAIR --llm "{$INT8}"
  python3 scripts/eval_long_nll.py --compare bf16 smooth pair
  mkdir -p /cache/refs/long-nll && cp $OUT/long_nll_*.pt /cache/refs/long-nll/
  for r in 1 2 3; do
    python3 scripts/bench_e2e.py --label fa2_bf16_r$r --pure --repeat 1 --points "4096:128"
    python3 scripts/bench_e2e.py --label smooth_r$r --pure --repeat 1 --points "4096:128" $SMOOTH --llm "{$INT8}"
    python3 scripts/bench_e2e.py --label pair_r$r --pure --repeat 1 --points "4096:128" $PAIR --llm "{$INT8}"
  done
fi

if [ "$SUITE" = longx ]; then
  cp /cache/refs/long-nll/long_nll_bf16.pt /cache/refs/long-nll/long_nll_pair.pt $OUT/ 2>/dev/null
  [ -f $OUT/long_nll_bf16.pt ] || python3 scripts/eval_long_nll.py --label bf16
  python3 scripts/eval_long_nll.py --label pair_f16qk $PAIR --env KVQ_PREFILL_QK=f16 --llm "{$INT8}"
  python3 scripts/eval_long_nll.py --compare bf16 pair pair_f16qk
fi

if [ "$SUITE" = nllx ]; then
  for v in pair smooth; do
    A=$([ $v = pair ] && echo "$PAIR" || echo "$SMOOTH")
    python3 scripts/eval_nll.py --refs $REFS --label qwen_${v}_f16qk $A --env KVQ_PREFILL_QK=f16 --llm "{$INT8}"
    python3 scripts/eval_nll.py --refs $REFS --label qwen_${v}_allshort $A --env KVQ_SHORT_Q=1000000 \
      --llm "{$INT8,\"enforce_eager\":true}"
  done
fi

if [ "$SUITE" = r1 ]; then
  M=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
  P=$(KVQ_TAG=r1-distill-qwen-7b bash -c 'source scripts/kvq_env.sh; echo $OURS')
  for task in aime24 aime25; do
    python3 scripts/run_eval.py --model $M --label r1_pair_default --task $task --temperature 0.6 --samples 8 \
      --max-tokens 32768 --max-model-len 34816 $P --llm "{$INT8}"
  done
fi
