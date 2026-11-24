#!/bin/bash
# MoE expert parallelism and EPLB headroom (W4A8C8 plan step 5 EPLB / step 6 EP; plan in docs/ext/moe-w4a8.md
# section 12), vLLM 0.33, Qwen3-30B-A3B, the QDA round-1 whole-model W4A8 variant of 46-v033-accqda.
#   bash scripts/ext_ep.sh m1   A100-80GB:1. Routing capture (capture_routing.py, vLLM's enable_return_routed_experts):
#                               W4A8 on gsm8k (1319, 5-shot), chat (ultrachat, 512), code (HumanEval, 164); BF16 on
#                               the first 100 gsm8k questions, to see whether quantization changes the routing
#                               statistics. The npz files stay on the Volume (/cache/routing); ep_load_sim.py reads them.
#   bash scripts/ext_ep.sh m2   A100-80GB:2. The same capture on Qwen3-235B-A22B (TP2, the W4A8 variant of 49-235b).
#   bash scripts/ext_ep.sh c2   A100-80GB:2. W4A8C8 (QDA round-1 scales of 46-v033-accqda) on all 1319 gsm8k questions:
#                               TP1, TP2, TP2 + EP2, DP2 + EP2, the EP layouts and TP1 twice (ep_smoke.py; per-question
#                               results for paired_runs.py).
#   bash scripts/ext_ep.sh c3   A100-80GB:2. W4A8C8 speed (bench_ep.py, 1024-token prompts, 128 generated, total batch
#                               2 / 32 / 128 / 512): two independent replicas, TP2, TP2 + EP2, DP2 + EP2; two rounds in
#                               opposite orders.
#   bash scripts/ext_ep.sh c4   A100-80GB:2. Qwen3-235B-A22B W4A8C8: speed of TP2 / TP2 + EP2 / DP2 + EP2 (two rounds,
#                               total batch 2 / 32 / 128), gsm8k 1319 under each (ep_smoke.py), torch-profiler step
#                               breakdown of TP2 and TP2 + EP2 at batch 64 (comm share for the EP Mega MoE question).
#   bash scripts/ext_ep.sh c4 acc2  (c5) 235B gsm8k again: TP2 + EP2 once more, TP2 + EP2 with the indexed gemm, TP2.
#   bash scripts/ext_ep.sh c4 a16moe  (c6) as acc2 with the experts' INT8 inputs off: TP2 and TP2 + EP2 twice each.
#   bash scripts/ext_ep.sh c1 [labels]  A100-80GB:2. EP smoke (ep_smoke.py, gsm8k 300 + routing of those requests):
#                               TP1 on one GPU and TP2 without EP as references, TP2 + EP2 (Humming switches to its
#                               grouped_contiguous gemm under EP), TP2 + EP2 with VLLM_HUMMING_MOE_GEMM_TYPE=indexed (the
#                               path measured so far), DP2 + EP2 (two coordinated engines, kvq/dp.py).
set -x
SUITE=$1
BF16=/wq/hf/hub/models--Qwen--Qwen3-30B-A3B/snapshots/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
QA8=/cache/ckpt/moe_qda1_w4pc_a8attn
HUM_INT8='VLLM_HUMMING_INPUT_QUANT_CONFIG={"dtype":"int8"}'
HUM='"moe_backend":"humming","linear_backend":"humming"'
[ -f $QA8/DONE ] || { echo "MISSING: $QA8"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv
F=$(python3 -c "import vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.\
compressed_tensors_moe_wna16 as m; print(m.__file__)")
sed -i 's/assert weight_quant.strategy == "group"/pass  # dropped by ext_ep.sh, test only/' $F
grep -c "dropped by ext_ep.sh" $F
show() { grep -E "^\[routing\]|^\[ep_smoke\]|Using .* gemm for humming|Using .*Experts|MoE backend|EP rank|expert_map|all2all|Traceback|Error" \
  $1 | grep -vE "Processed prompts" | cut -c1-400 | tail -${2:-8}; }
if [ "$SUITE" = m1 ]; then
  for w in gsm8k chat code; do
    n=0; [ $w = chat ] && n=512
    env "$HUM_INT8" python3 scripts/capture_routing.py --model $QA8 --label qda1_a8 --workload $w --n $n --llm "{$HUM}" \
      > $OUT/log_routing_$w.txt 2>&1 || echo "CAPTURE FAILED: $w"
    show $OUT/log_routing_$w.txt 4
  done
  python3 scripts/capture_routing.py --model $BF16 --label bf16 --workload gsm8k --n 100 > $OUT/log_routing_bf16.txt 2>&1 \
    || echo "CAPTURE FAILED: bf16"
  show $OUT/log_routing_bf16.txt 4
  ls -la /cache/routing
fi
if [ "$SUITE" = m2 ]; then   # A100-80GB:2: the 235B routing, TP2, the 49-235b variant
  Q235=/cache/ckpt/moe235_qda1_w4pc_a8attn
  for w in gsm8k chat code; do
    n=0; [ $w = chat ] && n=512
    env "$HUM_INT8" python3 scripts/capture_routing.py --model $Q235 --label q235_a8 --workload $w --n $n \
      --llm "{$HUM,\"tensor_parallel_size\":2}" > $OUT/log_routing_$w.txt 2>&1 || echo "CAPTURE FAILED: $w"
    show $OUT/log_routing_$w.txt 4
  done
  ls -la /cache/routing
fi
if [ "$SUITE" = c1 ]; then
  nvidia-smi topo -m
  ONLY=${2:-all}   # comma-separated labels to run, e.g. tp2,tp2ep2
  smoke() {  # label llm-json dp [ENV=value ...]
    local label=$1 llm=$2 dp=$3; shift 3
    [ "$ONLY" = all ] || [[ ",$ONLY," == *",$label,"* ]] || return 0
    local envs=()
    for kv in "$@"; do envs+=(--env "$kv"); done
    # timeout: a DP rank that dies leaves the other one waiting in a collective (50-ep-c1, first try)
    timeout 1200 python3 scripts/ep_smoke.py --model $QA8 --label $label --llm "$llm" --dp $dp "${envs[@]}" \
      > $OUT/log_$label.txt 2>&1 || echo "SMOKE FAILED: $label"
    show $OUT/log_$label.txt 10
  }
  smoke tp1 "{$HUM}" 1 "$HUM_INT8"
  smoke tp2 "{$HUM,\"tensor_parallel_size\":2}" 1 "$HUM_INT8"
  smoke tp2ep2 "{$HUM,\"tensor_parallel_size\":2,\"enable_expert_parallel\":true}" 1 "$HUM_INT8"
  smoke tp2ep2_indexed "{$HUM,\"tensor_parallel_size\":2,\"enable_expert_parallel\":true}" 1 "$HUM_INT8" \
    VLLM_HUMMING_MOE_GEMM_TYPE=indexed
  smoke dp2ep2 "{$HUM,\"enable_expert_parallel\":true}" 2 "$HUM_INT8"
fi

SC30=/cache/scales/qwen3-30b-a3b-moe_qda1_w4pc-a8/math_per_channel_rope_pair.safetensors   # 46-v033-accqda
C8LLM='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
C8ENV=(KVQ_SCALES=$SC30 KVQ_CFG=B_channel_qgroup32 KVQ_KERNEL=cuda)
if [ "$SUITE" = c2 ]; then   # A100-80GB:2: W4A8C8 accuracy on all 1319 gsm8k questions under each parallel layout
  [ -f $SC30 ] || { echo "MISSING: $SC30"; exit 1; }
  acc() {  # label llm-json dp
    timeout 1500 python3 scripts/ep_smoke.py --model $QA8 --label $1 --llm "$2" --dp $3 --n 1319 \
      --env "$HUM_INT8" $(printf -- '--env %s ' "${C8ENV[@]}") > $OUT/log_$1.txt 2>&1 || echo "ACC FAILED: $1"
    show $OUT/log_$1.txt 3
  }
  T1="{$HUM,$C8LLM}"; T2="{$HUM,$C8LLM,\"tensor_parallel_size\":2}"
  TE="{$HUM,$C8LLM,\"tensor_parallel_size\":2,\"enable_expert_parallel\":true}"; DE="{$HUM,$C8LLM,\"enable_expert_parallel\":true}"
  acc c8_tp1_r1 "$T1" 1; acc c8_tp2ep2_r1 "$TE" 1; acc c8_dp2ep2_r1 "$DE" 2; acc c8_tp2_r1 "$T2" 1
  acc c8_tp1_r2 "$T1" 1; acc c8_tp2ep2_r2 "$TE" 1; acc c8_dp2ep2_r2 "$DE" 2
fi
if [ "$SUITE" = c3 ]; then   # A100-80GB:2: W4A8C8 speed, two replicas vs TP2 vs TP2 + EP2 vs DP2 + EP2, two rounds
  [ -f $SC30 ] || { echo "MISSING: $SC30"; exit 1; }
  bench() {  # label llm-json dp [--replicas]
    local label=$1 llm=$2 dp=$3; shift 3
    timeout 1500 python3 scripts/bench_ep.py --model $QA8 --label $label --llm "$llm" --dp $dp "$@" \
      --env "$HUM_INT8" $(printf -- '--env %s ' "${C8ENV[@]}") > $OUT/log_$label.txt 2>&1 || echo "BENCH FAILED: $label"
    grep -E "^\[bench_ep\]|Traceback|Error" $OUT/log_$label.txt | grep -v "Processed prompts" | cut -c1-300 | tail -6
  }
  T1="{$HUM,$C8LLM}"; T2="{$HUM,$C8LLM,\"tensor_parallel_size\":2}"
  TE="{$HUM,$C8LLM,\"tensor_parallel_size\":2,\"enable_expert_parallel\":true}"; DE="{$HUM,$C8LLM,\"enable_expert_parallel\":true}"
  for r in 1 2; do
    if [ $r = 1 ]; then order="rep tp2 tp2ep2 dp2ep2"; else order="dp2ep2 tp2ep2 tp2 rep"; fi
    for c in $order; do
      case $c in
        rep) bench rep_r$r "$T1" 2 --replicas ;;
        tp2) bench tp2_r$r "$T2" 1 ;;
        tp2ep2) bench tp2ep2_r$r "$TE" 1 ;;
        dp2ep2) bench dp2ep2_r$r "$DE" 2 ;;
      esac
    done
  done
fi

if [ "$SUITE" = c4 ]; then   # A100-80GB:2: Qwen3-235B-A22B W4A8C8 (49-235b variant + TP2 scales) under TP2 / TP2+EP2 / DP2+EP2
  Q235=/cache/ckpt/moe235_qda1_w4pc_a8attn
  SC235=/cache/scales/qwen3-235b-a22b-moe235_qda1_w4pc-a8/math_tp2_per_channel_rope_pair.safetensors
  [ -f $SC235 ] || { echo "MISSING: $SC235"; exit 1; }
  E235=(KVQ_SCALES=$SC235 KVQ_CFG=B_channel_qgroup32 KVQ_KERNEL=cuda)
  envs() { printf -- '--env %s ' "$HUM_INT8" "${E235[@]}"; }
  T2="{$HUM,$C8LLM,\"tensor_parallel_size\":2}"
  TE="{$HUM,$C8LLM,\"tensor_parallel_size\":2,\"enable_expert_parallel\":true}"; DE="{$HUM,$C8LLM,\"enable_expert_parallel\":true}"
  b235() {  # label llm-json dp
    timeout 2400 python3 scripts/bench_ep.py --model $Q235 --label $1 --llm "$2" --dp $3 --batch 2,32,128 \
      --env "$HUM_INT8" $(printf -- '--env %s ' "${E235[@]}") > $OUT/log_$1.txt 2>&1 || echo "BENCH FAILED: $1"
    grep -E "^\[bench_ep\]|Traceback|Error" $OUT/log_$1.txt | grep -v "Processed prompts" | cut -c1-300 | tail -5
  }
  a235() {  # label llm-json dp [ENV=value]
    local extra=(); [ -n "$4" ] && extra=(--env "$4")
    timeout 2400 python3 scripts/ep_smoke.py --model $Q235 --label $1 --llm "$2" --dp $3 --n 1319 \
      --env "$HUM_INT8" $(printf -- '--env %s ' "${E235[@]}") "${extra[@]}" > $OUT/log_$1.txt 2>&1 || echo "ACC FAILED: $1"
    show $OUT/log_$1.txt 3
  }
  p235() {  # label llm-json   (moe shapes: TP2 splits the 1536 intermediate, EP keeps it whole)
    timeout 2400 python3 scripts/profile_moe.py --model $Q235 --label $1 --llm "$2" --batch 64 --ctx 1024 \
      --env "$HUM_INT8" $(printf -- '--env %s ' "${E235[@]}") > $OUT/log_prof_$1.txt 2>&1 || echo "PROFILE FAILED: $1"
    grep -E "^\[profile_moe\]|Traceback|Error" $OUT/log_prof_$1.txt | grep -v "Processed prompts" | cut -c1-200 | tail -3
  }
  if [ "$2" = a16moe ]; then   # c6: the same with the experts' INT8 inputs off (Humming W4A16 MoE; attention W4A8, C8 on)
    a16() {  # label llm-json
      timeout 2400 python3 scripts/ep_smoke.py --model $Q235 --label $1 --llm "$2" --dp 1 --n 1319 \
        $(printf -- '--env %s ' "${E235[@]}") > $OUT/log_$1.txt 2>&1 || echo "ACC FAILED: $1"
      show $OUT/log_$1.txt 3
    }
    a16 a16moe_tp2_r1 "$T2"; a16 a16moe_tp2ep2_r1 "$TE"; a16 a16moe_tp2_r2 "$T2"; a16 a16moe_tp2ep2_r2 "$TE"
    exit 0
  fi
  if [ "$2" = acc2 ]; then   # c5: is the 235B TP2 + EP2 gsm8k drop of c4 noise or the grouped gemm? repeat + indexed
    a235 c8_tp2ep2_r2 "$TE" 1
    a235 c8_tp2ep2_indexed "$TE" 1 VLLM_HUMMING_MOE_GEMM_TYPE=indexed
    a235 c8_tp2_r2 "$T2" 1
    exit 0
  fi
  b235 tp2_r1 "$T2" 1; b235 tp2ep2_r1 "$TE" 1; b235 dp2ep2_r1 "$DE" 2
  b235 dp2ep2_r2 "$DE" 2; b235 tp2ep2_r2 "$TE" 1; b235 tp2_r2 "$T2" 1
  a235 c8_tp2 "$T2" 1; a235 c8_tp2ep2 "$TE" 1; a235 c8_dp2ep2 "$DE" 2
  p235 tp2 "$T2"; p235 tp2ep2 "$TE"
  python3 scripts/profile_moe_analyze.py $OUT --moe-shapes 1536x4096,4096x768,3072x4096,4096x1536 \
    --json $OUT/profile_moe_summary.json > $OUT/profile_moe_summary.txt 2>&1
  grep -E "^== |by_category_ms_per_step|gpu_busy_ms_per_step" -A0 $OUT/profile_moe_summary.txt | head -24
fi
