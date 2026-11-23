#!/bin/bash
# W4A8C8 plan step 6, first part: the vLLM 0.33 port with only C8 on (BF16 weights, Qwen2.5-7B unless noted), each
# feature tested where it touches the INT8 backend, against BF16 run the same way (the noise floor). Default int8
# configuration (scripts/kvq_env.sh: RoPE-pair scales, q per 32 channels). CUDA graphs are covered by the regression
# (results/41-v033-regress: GSM8K under graphs, tests/test_cudagraph.py).
#   bash scripts/ext_compat033.sh one     (A100-80GB)
#     cache   prefix caching and chunked prefill: check_cache_paths.py (shared 5-shot prefix, plain / prefix x2 /
#             256-token chunks, BF16 and int8), and the short teacher-forced NLL with 512-token chunks
#     spec    ngram on Qwen2.5-7B (k = 4), GSM8K 500, with and without speculation, BF16 and int8; draft_model
#             (Qwen2.5-1.5B target, 0.5B draft, k = 4: none / BF16+BF16 / int8 target + BF16 draft / int8 + int8)
#     pd      vLLM's ExampleConnector (producer / consumer / colocated, one GPU), GSM8K 500, BF16 and int8
#   bash scripts/ext_compat033.sh two     (A100-80GB:2)
#     TP2 and PP2: short NLL and GSM8K 1319 with flips, BF16 and int8; DP2: GSM8K 1319; PD over NCCL with our
#     connector (kvq/pd_nccl.py), GSM8K 500
#   bash scripts/ext_compat033.sh pdcheck  (A100-80GB:2)  the NCCL PD round again with KVQ_PD_CHECKSUM=1: every request's
#             pages gathered on P against the same pages read back from D's cache, and consumer vs colocated flips
#   bash scripts/ext_compat033.sh sdmixed  (A100-80GB)  int8 target + BF16 draft (0.33: the draft inherits the target's
#             CUSTOM backend unless speculative_config names one, and CUSTOM only takes int8_static)
#   bash scripts/ext_compat033.sh pdw4    (A100-80GB:2)  step 6 for the final dense W4A8C8 (Qwen3-8B, QDA round 2 +
#             down_proj W8A8, project 5's checkpoint and its own C8 scales): the NCCL PD round with checksums, W4A8 with
#             a BF16 cache (c16) and with C8 (c8); consumer vs colocated flips on the same weights
#   bash scripts/ext_compat033.sh pdw4b   (A100-80GB:2)  44-v033-pdw4 gave W4A8C8 consumer 91.6 vs colocated 94.4
#             (+4 / -18, p ~ 0.004) while W4A8 with a BF16 cache was +14 / -11: the C8 round once more, and Qwen3-8B with
#             BF16 weights, BF16 cache and C8 (its own BF16 scales), to see whether a gap repeats and whether it needs W4A8
#   bash scripts/ext_compat033.sh batchinv (A100-80GB)  batch invariance of the Linear layers (scripts/batch_invariance.py):
#             the final W4A8 checkpoint (Humming W4A8 + CUTLASS W8A8 down_proj) and Qwen3-8B BF16 as the control
#   bash scripts/ext_compat033.sh sdmixed1 (A100-80GB)  the same on the V1 model runner (VLLM_USE_V2_MODEL_RUNNER=0):
#             43-v033-sdmixed showed the V2 runner's draft_model speculator (standalone_ar/speculator.py) applies
#             speculative_config.kv_cache_dtype but not attention_backend; the V1 proposer applies both
set -x
SUITE=$1
source scripts/kvq_env.sh                 # S, CFG, OURS, INT8: the default (pair scales, q groups)
R=/cache/refs/qwen2.5-7b
REFS="$R/eval_fa2_gsm8k.jsonl $R/eval_fa2_aime24.jsonl"
summ() {  # summ a b: flips of run b against run a (GSM8K jsonl in $OUT)
  python3 scripts/eval_summary.py $OUT/eval_$1_gsm8k.jsonl $OUT/eval_$2_gsm8k.jsonl > $OUT/summary_$2_vs_$1.json
  echo "[summary] $2 vs $1: $(grep -E '"(acc_a|acc_b|gained|lost|identical_outputs)"' $OUT/summary_$2_vs_$1.json | tr -d ' \n')"
}

if [ "$SUITE" = one ]; then
  # --- prefix caching, chunked prefill
  for m in plain prefix chunk; do
    python3 scripts/check_cache_paths.py --label bf16 --mode $m
    python3 scripts/check_cache_paths.py --label int8 --mode $m $OURS --llm "{$INT8}"
  done
  python3 scripts/check_cache_paths.py --compare bf16 int8
  python3 scripts/eval_nll.py --refs $REFS --label fa2_chunk512 --llm '{"max_num_batched_tokens":512}'
  python3 scripts/eval_nll.py --refs $REFS --label int8_chunk512 $OURS --llm "{$INT8,\"max_num_batched_tokens\":512}"
  # --- speculative decoding: ngram on the 7B
  NG='"speculative_config":{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4,"prompt_lookup_min":2}'
  python3 scripts/run_eval.py --label fa2_n500 --task gsm8k --n 500
  python3 scripts/run_eval.py --label ng_fa2 --task gsm8k --n 500 --llm "{$NG}"
  python3 scripts/run_eval.py --label int8_n500 --task gsm8k --n 500 $OURS --llm "{$INT8}"
  python3 scripts/run_eval.py --label ng_int8 --task gsm8k --n 500 $OURS --llm "{$INT8,$NG}"
  summ fa2_n500 ng_fa2; summ int8_n500 ng_int8; summ fa2_n500 int8_n500; summ ng_fa2 ng_int8
  # --- draft_model: 1.5B target, 0.5B draft (equal vocab sizes); per-channel max scales with q groups (no RoPE-pair
  #     files for these two; the draft's own cache reads KVQ_DRAFT_SCALES)
  T=Qwen/Qwen2.5-1.5B-Instruct
  SD="--env KVQ_SCALES=/cache/scales/qwen2.5-1.5b/math_per_channel_max.safetensors --env KVQ_CFG=B_channel_qgroup32 \
--env KVQ_KERNEL=cuda --env KVQ_DRAFT_SCALES=/cache/scales/qwen2.5-0.5b/math_per_channel_max.safetensors"
  DRAFT='"method":"draft_model","model":"Qwen/Qwen2.5-0.5B-Instruct","num_speculative_tokens":4'
  python3 scripts/run_eval.py --model $T --label sd_none_bf16 --task gsm8k --n 500
  python3 scripts/run_eval.py --model $T --label sd_none_int8 --task gsm8k --n 500 $SD --llm "{$INT8}"
  python3 scripts/run_eval.py --model $T --label sd_bf16_bf16 --task gsm8k --n 500 --llm "{\"speculative_config\":{$DRAFT}}"
  python3 scripts/run_eval.py --model $T --label sd_int8_bf16 --task gsm8k --n 500 $SD \
    --llm "{$INT8,\"speculative_config\":{$DRAFT,\"kv_cache_dtype\":\"auto\",\"attention_backend\":\"FLASH_ATTN\"}}"
  python3 scripts/run_eval.py --model $T --label sd_int8_int8 --task gsm8k --n 500 $SD \
    --llm "{$INT8,\"speculative_config\":{$DRAFT,\"attention_backend\":\"CUSTOM\"}}"
  summ sd_none_bf16 sd_bf16_bf16; summ sd_none_int8 sd_int8_bf16; summ sd_none_int8 sd_int8_int8
  summ sd_none_bf16 sd_none_int8
  # --- PD with ExampleConnector, one GPU (as ext_pd.sh)
  for kv in bf16 int8; do
    rm -rf /tmp/kvstore && mkdir -p /tmp/kvstore
    if [ $kv = int8 ]; then E="$OURS"; L="{$INT8}"; else E=""; L='{}'; fi
    python3 scripts/pd_offline.py --role producer --label $kv $E --llm "$L"
    python3 scripts/pd_offline.py --role consumer --label $kv $E --llm "$L"
    python3 scripts/pd_offline.py --role colocated --label $kv $E --llm "$L"
  done
fi

if [ "$SUITE" = two ]; then
  for par in tp pp; do
    P='"tensor_parallel_size":2'; [ $par = pp ] && P='"pipeline_parallel_size":2'
    python3 scripts/eval_nll.py --refs $REFS --label fa2_${par}2 --llm "{$P}"
    python3 scripts/eval_nll.py --refs $REFS --label int8_${par}2 $OURS --llm "{$INT8,$P}"
    python3 scripts/run_eval.py --label fa2_${par}2 --task gsm8k --llm "{$P}"
    python3 scripts/run_eval.py --label int8_${par}2 --task gsm8k $OURS --llm "{$INT8,$P}"
    summ fa2_${par}2 int8_${par}2
  done
  python3 scripts/run_eval.py --label fa2_dp2 --task gsm8k --dp 2
  python3 scripts/run_eval.py --label int8_dp2 --task gsm8k --dp 2 $OURS --llm "{$INT8}"
  summ fa2_dp2 int8_dp2
  # PD over NCCL with our connector, GPU 0 -> GPU 1 (as ext_pd_nccl.sh, default int8 configuration)
  port=29611
  for kv in bf16 int8; do
    if [ $kv = int8 ]; then E="$OURS"; L="{$INT8}"; else E=""; L='{}'; fi
    rm -rf /tmp/pd_sync
    CUDA_VISIBLE_DEVICES=0,1 python3 scripts/pd_nccl.py --role producer --label $kv --n 500 --port $port $E --llm "$L" \
      > $OUT/producer_$kv.log 2>&1 &
    PROD=$!
    CUDA_VISIBLE_DEVICES=1,0 python3 scripts/pd_nccl.py --role consumer --label $kv --n 500 --port $port $E --llm "$L"
    echo "consumer exit=$?"
    wait $PROD; echo "producer exit=$?"
    tail -3 $OUT/producer_$kv.log
    port=$((port + 1))
    CUDA_VISIBLE_DEVICES=0 python3 scripts/pd_nccl.py --role colocated --label $kv --n 500 $E --llm "$L"
  done
fi

if [ "$SUITE" = sdmixed ]; then
  T=Qwen/Qwen2.5-1.5B-Instruct
  SD="--env KVQ_SCALES=/cache/scales/qwen2.5-1.5b/math_per_channel_max.safetensors --env KVQ_CFG=B_channel_qgroup32 \
--env KVQ_KERNEL=cuda"
  DRAFT='"method":"draft_model","model":"Qwen/Qwen2.5-0.5B-Instruct","num_speculative_tokens":4'
  python3 scripts/run_eval.py --model $T --label sd_none_int8 --task gsm8k --n 500 $SD --llm "{$INT8}"
  python3 scripts/run_eval.py --model $T --label sd_int8_bf16 --task gsm8k --n 500 $SD \
    --llm "{$INT8,\"speculative_config\":{$DRAFT,\"kv_cache_dtype\":\"auto\",\"attention_backend\":\"FLASH_ATTN\"}}"
  summ sd_none_int8 sd_int8_bf16
fi

if [ "$SUITE" = pdcheck ]; then
  export KVQ_PD_CHECKSUM=1
  port=29631
  for kv in bf16 int8; do
    if [ $kv = int8 ]; then E="$OURS"; L="{$INT8}"; else E=""; L='{}'; fi
    rm -rf /tmp/pd_sync
    CUDA_VISIBLE_DEVICES=0,1 python3 scripts/pd_nccl.py --role producer --label $kv --n 500 --port $port $E --llm "$L" \
      > $OUT/producer_$kv.log 2>&1 &
    PROD=$!
    CUDA_VISIBLE_DEVICES=1,0 python3 scripts/pd_nccl.py --role consumer --label $kv --n 500 --port $port $E --llm "$L"
    echo "consumer exit=$?"
    wait $PROD; echo "producer exit=$?"
    port=$((port + 1))
    CUDA_VISIBLE_DEVICES=0 python3 scripts/pd_nccl.py --role colocated --label $kv --n 500 $E --llm "$L"
    python3 scripts/pd_nccl.py --role check --label $kv
  done
fi

if [ "$SUITE" = sdmixed1 ]; then
  T=Qwen/Qwen2.5-1.5B-Instruct
  SD="--env KVQ_SCALES=/cache/scales/qwen2.5-1.5b/math_per_channel_max.safetensors --env KVQ_CFG=B_channel_qgroup32 \
--env KVQ_KERNEL=cuda --env VLLM_USE_V2_MODEL_RUNNER=0"
  DRAFT='"method":"draft_model","model":"Qwen/Qwen2.5-0.5B-Instruct","num_speculative_tokens":4'
  python3 scripts/run_eval.py --model $T --label sd1_none_int8 --task gsm8k --n 500 $SD --llm "{$INT8}"
  python3 scripts/run_eval.py --model $T --label sd1_int8_bf16 --task gsm8k --n 500 $SD \
    --llm "{$INT8,\"speculative_config\":{$DRAFT,\"kv_cache_dtype\":\"auto\",\"attention_backend\":\"FLASH_ATTN\"}}"
  summ sd1_none_int8 sd1_int8_bf16
fi

if [ "$SUITE" = pdw4 ]; then
  export KVQ_PD_CHECKSUM=1 KVQ_THINKING=0
  Q=/wq/ckpt/qda2_w4pc_down8_w4a8
  KC='"kernel_config":{"linear_backend_per_quant":{"mixed_precision":"humming"}}'
  QS="--env KVQ_SCALES=/cache/scales/qwen3-8b-qda2-w4a8/math_per_channel_rope_pair.safetensors --env KVQ_CFG=B_channel_qgroup32 --env KVQ_KERNEL=cuda"
  port=29651
  for kv in c16 c8; do
    if [ $kv = c8 ]; then E="$QS"; L="{$KC,$INT8}"; else E=""; L="{$KC}"; fi
    rm -rf /tmp/pd_sync
    CUDA_VISIBLE_DEVICES=0,1 python3 scripts/pd_nccl.py --model $Q --role producer --label w4a8_$kv --n 500 --port $port \
      $E --llm "$L" > $OUT/producer_w4a8_$kv.log 2>&1 &
    PROD=$!
    CUDA_VISIBLE_DEVICES=1,0 python3 scripts/pd_nccl.py --model $Q --role consumer --label w4a8_$kv --n 500 --port $port \
      $E --llm "$L"
    echo "consumer exit=$?"
    wait $PROD; echo "producer exit=$?"
    grep -E "Using .*Kernel|InputQuantization|kvq:" $OUT/producer_w4a8_$kv.log | sort -u | head -5
    port=$((port + 1))
    CUDA_VISIBLE_DEVICES=0 python3 scripts/pd_nccl.py --model $Q --role colocated --label w4a8_$kv --n 500 $E --llm "$L"
    python3 scripts/pd_nccl.py --role check --label w4a8_$kv
  done
fi

pd_arm() {  # label model port [pd_nccl args...]: producer + consumer over NCCL, colocated, check
  local label=$1 model=$2 port=$3; shift 3
  rm -rf /tmp/pd_sync
  CUDA_VISIBLE_DEVICES=0,1 python3 scripts/pd_nccl.py --model $model --role producer --label $label --n 500 --port $port \
    "$@" > $OUT/producer_$label.log 2>&1 &
  local prod=$!
  CUDA_VISIBLE_DEVICES=1,0 python3 scripts/pd_nccl.py --model $model --role consumer --label $label --n 500 --port $port \
    "$@" > $OUT/consumer_$label.log 2>&1
  echo "consumer exit=$?"
  wait $prod; echo "producer exit=$? (1 at engine teardown after all sends is known, 43-v033-pdcheck)"
  CUDA_VISIBLE_DEVICES=0 python3 scripts/pd_nccl.py --model $model --role colocated --label $label --n 500 "$@" \
    > $OUT/colocated_$label.log 2>&1
  python3 scripts/pd_nccl.py --role check --label $label
}
if [ "$SUITE" = pdw4b ]; then
  export KVQ_PD_CHECKSUM=1 KVQ_THINKING=0
  Q=/wq/ckpt/qda2_w4pc_down8_w4a8
  KC='"kernel_config":{"linear_backend_per_quant":{"mixed_precision":"humming"}}'
  QK="--env KVQ_CFG=B_channel_qgroup32 --env KVQ_KERNEL=cuda"
  pd_arm w4a8_c8_r2 $Q 29661 --env KVQ_SCALES=/cache/scales/qwen3-8b-qda2-w4a8/math_per_channel_rope_pair.safetensors \
    $QK --llm "{$KC,$INT8}"
  pd_arm q3bf16_c16 Qwen/Qwen3-8B 29662 --llm '{}'
  pd_arm q3bf16_c8 Qwen/Qwen3-8B 29663 --env KVQ_SCALES=/cache/scales/qwen3-8b/math_per_channel_rope_pair.safetensors \
    $QK --llm "{$INT8}"
fi

if [ "$SUITE" = batchinv ]; then
  Q=/wq/ckpt/qda2_w4pc_down8_w4a8
  python3 scripts/batch_invariance.py --model $Q --label w4a8 \
    --llm '{"kernel_config":{"linear_backend_per_quant":{"mixed_precision":"humming"}}}' > $OUT/bi_w4a8.log 2>&1 \
    || echo "FAILED: w4a8"
  python3 scripts/batch_invariance.py --model Qwen/Qwen3-8B --label bf16 > $OUT/bi_bf16.log 2>&1 || echo "FAILED: bf16"
  grep -h "^\[bi\]\|Traceback\|Error" $OUT/bi_w4a8.log $OUT/bi_bf16.log | cut -c1-300
fi
