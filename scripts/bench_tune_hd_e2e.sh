#!/bin/bash
# Real models of the new head dims under the INT8 backend (A100): math calibration, GSM8K bf16 vs int8,
# teacher-forced NLL of the bf16 answers (default routing, and every row on the INT8 kernel).
#   bash scripts/bench_tune_hd_e2e.sh "tiiuae/Falcon3-7B-Instruct falcon3-7b" ...   (model tag pairs)
set -x
INT8='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
for spec in "$@"; do
  set -- $spec
  M=$1; T=$2
  python3 -c "from transformers import AutoConfig as A; c=A.from_pretrained('$M'); print('$M', 'head_dim', getattr(c, 'head_dim', None) or c.hidden_size // c.num_attention_heads, 'heads', c.num_attention_heads, c.num_key_value_heads)"
  python3 scripts/calibrate.py --model $M --tag $T --calib math --n 256 || continue
  S=/cache/scales/$T/math_per_channel_max_smooth.safetensors
  OURS="--env KVQ_SCALES=$S --env KVQ_KERNEL=cuda --env KVQ_CFG=B_channel_smooth"
  python3 scripts/run_eval.py --model $M --label ${T}_bf16 --task gsm8k --max-tokens 768
  python3 scripts/run_eval.py --model $M --label ${T}_int8 --task gsm8k --max-tokens 768 $OURS --llm "{$INT8}"
  python3 scripts/compare_runs.py $OUT/eval_${T}_bf16_gsm8k.jsonl $OUT/eval_${T}_int8_gsm8k.jsonl > $OUT/compare_${T}.json
  R=$OUT/eval_${T}_bf16_gsm8k.jsonl
  python3 scripts/eval_nll.py --model $M --refs $R --label ${T}_bf16
  python3 scripts/eval_nll.py --model $M --refs $R --label ${T}_int8 $OURS --llm "{$INT8}"
  python3 scripts/eval_nll.py --model $M --refs $R --label ${T}_int8_allshort $OURS --env KVQ_SHORT_Q=1000000 \
    --llm "{$INT8,\"enforce_eager\":true}"
done
