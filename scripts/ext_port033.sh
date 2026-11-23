#!/bin/bash
# Regression of the vLLM 0.33 port (W4A8C8 plan step 1) on Qwen2.5-7B: int8 against BF16 of the same version.
#   bash scripts/ext_port033.sh regress
#   tests, then GSM8K 1319 (CUDA graphs) BF16 and the default int8 with per-question flips, then the short teacher-forced
#   NLL (GSM8K / AIME24 refs of 0.32's BF16) with default routing and with every row on the decode kernel.
#   0.32 baseline (results/35-qgroup-acc): GSM8K 92.19% / 91.66% (+9 / -16), NLL delta +0.0005 / +0.0010.
set -x
SUITE=$1
source scripts/kvq_env.sh                 # S, CFG, OURS, INT8: the default (pair scales, q groups)
R=/cache/refs/qwen2.5-7b
REFS="$R/eval_fa2_gsm8k.jsonl $R/eval_fa2_aime24.jsonl"
if [ "$SUITE" = regress ]; then
  python3 -m pytest -q -p no:cacheprovider tests 2>&1 | tail -30
  python3 scripts/run_eval.py --label fa2 --task gsm8k --max-tokens 1024
  python3 scripts/run_eval.py --label int8 --task gsm8k --max-tokens 1024 $OURS --llm "{$INT8}"
  python3 scripts/eval_summary.py $OUT/eval_fa2_gsm8k.jsonl $OUT/eval_int8_gsm8k.jsonl > $OUT/summary_int8_gsm8k.json
  python3 scripts/eval_summary.py $R/eval_fa2_gsm8k.jsonl $OUT/eval_fa2_gsm8k.jsonl > $OUT/summary_fa2_v033_vs_v032_gsm8k.json
  python3 scripts/eval_nll.py --refs $REFS --label fa2
  python3 scripts/eval_nll.py --refs $REFS --label int8 $OURS --llm "{$INT8}"
  python3 scripts/eval_nll.py --refs $REFS --label int8_allshort $OURS --env KVQ_SHORT_Q=1000000 \
    --llm "{$INT8,\"enforce_eager\":true}"
fi
