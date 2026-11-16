#!/bin/bash
# Prefill kernel: GSM8K (1319, CUDA graphs) and teacher-forced NLL with long rows on the prefill kernel
# (default, int8 QK) and its fp16-QK variant; the earlier long path (KVQ_LONG=fa2) for reference.
set -x
# The int8 arm uses the project default (scripts/kvq_env.sh, RoPE-pair scales); its results/ from before
# the switch were measured with KVQ_VARIANT=smooth.
source scripts/kvq_env.sh
R=/cache/refs/qwen2.5-7b
REFS="$R/eval_fa2_gsm8k.jsonl $R/eval_fa2_aime24.jsonl"
python3 scripts/run_eval.py --label ours_int8 --task gsm8k --max-tokens 1024 $OURS --llm "{$INT8}"
python3 scripts/compare_runs.py $R/eval_fa2_gsm8k.jsonl $OUT/eval_ours_int8_gsm8k.jsonl > $OUT/compare_fa2_ours_int8.json
python3 scripts/eval_nll.py --refs $REFS --label fa2
python3 scripts/eval_nll.py --refs $REFS --label ours_int8 $OURS --llm "{$INT8}"
python3 scripts/eval_nll.py --refs $REFS --label ours_int8_f16qk $OURS --env KVQ_PREFILL_QK=f16 --llm "{$INT8}"
python3 scripts/eval_nll.py --refs $REFS --label ours_int8_fa2path $OURS --env KVQ_LONG=fa2 --llm "{$INT8}"
