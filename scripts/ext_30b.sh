#!/bin/bash
# Qwen3-30B-A3B as the main model of the write-up (user, 11-24, through the forked session: start from 30B-A3B, not
# Qwen3-8B / Qwen2.5-7B). The C8-only measurements done on the dense models, repeated on 30B-A3B, vLLM 0.33, A100-80GB.
# C8 = BF16 weights + our INT8 KV (RoPE-pair per-channel scales calibrated on the BF16 model in 44-v033-moe4, q per 32
# channels, CUDA kernel), against BF16 weights + BF16 KV (FA2).
#   bash scripts/ext_30b.sh speed        A100-80GB:1. As the Qwen2.5-7B group: decode attention kernel vs FA2 at 30B's
#                                        shapes (bench_kernels.py --hq 32 --hkv 4); pure decode TPOT (bench_e2e.py --pure,
#                                        points inside BF16's KV capacity, 3 repeats); throughput when KV capacity caps
#                                        concurrency (--throughput 64: 6144-token prompts, 1024 generated); KV capacity
#   bash scripts/ext_30b.sh aime ARM T   A100-80GB:2 (--dp 2), one container per arm (bf16 | c8) and task (aime24 | aime25):
#                                        thinking mode, 8 samples, temperature 0.6, top_p 0.95, up to 32k tokens, as
#                                        Qwen3-8B's 41-v033-aime / 43-v033-aime25; run_eval.py records wall time
#   bash scripts/ext_30b.sh sd           A100-80GB:1. draft_model speculation, Qwen3-0.6B draft (BF16 cache), k = 4,
#                                        V1 model runner (44-v033-sdmixed1): BF16 target with / without, C8 target with /
#                                        without; GSM8K 500 non-thinking, acceptance and paired flips
#   bash scripts/ext_30b.sh pd           A100-80GB:2. PD over NCCL with checksums (pd_nccl.py, KVQ_PD_CHECKSUM=1),
#                                        GSM8K 500: BF16 KV, C8, and the whole-model W4A8C8 (QDA round 1, 46-v033-accqda);
#                                        consumer vs colocated flips on the same weights
# CUDA graphs are on in every run here (vLLM's default FULL_AND_PIECEWISE); no eager comparison.
set -x
SUITE=$1
M=/wq/hf/hub/models--Qwen--Qwen3-30B-A3B/snapshots/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
C8='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
SC=/cache/scales/qwen3-30b-a3b/math_per_channel_rope_pair.safetensors
E8="--env KVQ_SCALES=$SC --env KVQ_CFG=B_channel_qgroup32 --env KVQ_KERNEL=cuda"
[ -f $SC ] || { echo "MISSING: $SC"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv
summ() {  # summ a b: flips of run b against run a (GSM8K jsonl in $OUT)
  python3 scripts/eval_summary.py $OUT/eval_$1_gsm8k.jsonl $OUT/eval_$2_gsm8k.jsonl > $OUT/summary_$2_vs_$1.json
  echo "[summary] $2 vs $1: $(grep -E '"(acc_a|acc_b|gained|lost|identical_outputs)"' $OUT/summary_$2_vs_$1.json | tr -d ' \n')"
}
if [ "$SUITE" = speed ]; then
  python3 scripts/bench_kernels.py --tag a100_q30b --hq 32 --hkv 4 > $OUT/log_kernels.txt 2>&1 || echo "KERNELS FAILED"
  grep -E '"batch"|Traceback|Error' $OUT/log_kernels.txt | grep -v tokens | cut -c1-260 | head -30
  P="1024:32,96;4096:8,24;16384:2,6;32768:1,3"
  for arm in bf16 c8; do
    if [ $arm = c8 ]; then E="$E8"; L="{$C8}"; else E=""; L='{}'; fi
    python3 scripts/bench_e2e.py --model $M --label $arm --points "$P" --out-len 128 --pure --repeat 3 $E --llm "$L" \
      > $OUT/log_pure_$arm.txt 2>&1 || echo "PURE FAILED: $arm"
    grep -E '^\{"ctx"|Traceback|Error' $OUT/log_pure_$arm.txt | cut -c1-200
    python3 scripts/bench_e2e.py --model $M --label $arm --throughput 64 $E --llm "$L" > $OUT/log_tput_$arm.txt 2>&1 \
      || echo "TPUT FAILED: $arm"
    grep -E '^\{"requests"|Traceback|Error' $OUT/log_tput_$arm.txt | cut -c1-200
    python3 -c "import json; print('[kv] $arm', json.load(open('$OUT/e2e_${arm}_tput.json'))['kv_capacity_tokens'])"
  done
fi
if [ "$SUITE" = pure32k ]; then   # the 32k points of speed: bench_e2e's max_model_len 32768 refused 32768 + 256 tokens
  for arm in bf16 c8; do
    if [ $arm = c8 ]; then E="$E8"; L="{$C8,\"max_model_len\":33280}"; else E=""; L='{"max_model_len":33280}'; fi
    python3 scripts/bench_e2e.py --model $M --label ${arm}_32k --points "32768:1,3" --out-len 128 --pure --repeat 3 $E \
      --llm "$L" > $OUT/log_pure32k_$arm.txt 2>&1 || echo "PURE FAILED: $arm"
    grep -E '^\{"ctx"|Traceback|Error' $OUT/log_pure32k_$arm.txt | cut -c1-200
  done
fi
if [ "$SUITE" = aime ]; then
  ARM=$2; TASK=$3
  export KVQ_THINKING=1
  # A100-80GB:2, two independent engines (--dp 2, each on its contiguous half of the problems): a BF16 engine at 0.85
  # keeps ~5 GB of KV next to 61 GB of weights, one 32k sequence, and one task would run past the 10500 s container limit.
  # 0.92 for both arms (~100k tokens of BF16 KV).
  G='"gpu_memory_utilization":0.92'
  if [ "$ARM" = c8 ]; then E="$E8"; L="{$C8,$G}"; else E=""; L="{$G}"; fi
  python3 scripts/run_eval.py --model $M --label ${ARM}_think --task $TASK --temperature 0.6 --samples 8 --dp 2 \
    --max-tokens 32768 --max-model-len 34816 $E --llm "$L" > $OUT/log_${ARM}_$TASK.txt 2>&1 || echo "AIME FAILED"
  grep -E "accuracy|wall|Traceback|Error|KV cache size" $OUT/log_${ARM}_$TASK.txt | grep -v "Processed prompts" \
    | cut -c1-260 | tail -6
fi
if [ "$SUITE" = sd ]; then
  export KVQ_THINKING=0
  V1="--env VLLM_USE_V2_MODEL_RUNNER=0"
  DRAFT='"method":"draft_model","model":"Qwen/Qwen3-0.6B","num_speculative_tokens":4'
  python3 scripts/run_eval.py --model $M --label sd_none_bf16 --task gsm8k --n 500 $V1 --llm '{}'
  python3 scripts/run_eval.py --model $M --label sd_bf16_bf16 --task gsm8k --n 500 $V1 \
    --llm "{\"speculative_config\":{$DRAFT}}"
  python3 scripts/run_eval.py --model $M --label sd_none_c8 --task gsm8k --n 500 $V1 $E8 --llm "{$C8}"
  python3 scripts/run_eval.py --model $M --label sd_c8_bf16 --task gsm8k --n 500 $V1 $E8 \
    --llm "{$C8,\"speculative_config\":{$DRAFT,\"kv_cache_dtype\":\"auto\",\"attention_backend\":\"FLASH_ATTN\"}}"
  summ sd_none_bf16 sd_bf16_bf16; summ sd_none_c8 sd_c8_bf16; summ sd_none_bf16 sd_none_c8; summ sd_bf16_bf16 sd_c8_bf16
  for l in sd_bf16_bf16 sd_c8_bf16; do
    python3 -c "import json; d=json.load(open('$OUT/eval_${l}_gsm8k.json')); print('[spec] $l', json.dumps(d.get('spec_decode'))[:400])"
  done
fi
pd_arm() {  # label model port [pd_nccl args...]: producer + consumer over NCCL, colocated, check (ext_compat033.sh)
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
if [ "$SUITE" = pd ]; then
  export KVQ_PD_CHECKSUM=1 KVQ_THINKING=0
  QA8=/cache/ckpt/moe_qda1_w4pc_a8attn
  SQ=/cache/scales/qwen3-30b-a3b-moe_qda1_w4pc-a8/math_per_channel_rope_pair.safetensors
  HUM='"moe_backend":"humming","linear_backend":"humming"'
  F=$(python3 -c "import vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.\
compressed_tensors_moe_wna16 as m; print(m.__file__)")
  sed -i 's/assert weight_quant.strategy == "group"/pass  # dropped by ext_30b.sh, test only/' $F
  # BF16 weights are 61 GB: pd_nccl's consumer default of 0.8 x 80 GB would leave no KV; 0.92 for every role leaves
  # ~6 GB unreserved for the KV that arrived and is not loaded yet (GSM8K prompts: ~100 MB each)
  G='"gpu_memory_utilization":0.92'
  pd_arm q30_c16 $M 29671 --llm "{$G}"
  pd_arm q30_c8 $M 29672 $E8 --llm "{$C8,$G}"
  pd_arm q30_w4a8c8 $QA8 29673 --env 'VLLM_HUMMING_INPUT_QUANT_CONFIG={"dtype":"int8"}' --env KVQ_SCALES=$SQ \
    --env KVQ_CFG=B_channel_qgroup32 --env KVQ_KERNEL=cuda --llm "{$HUM,$C8}"
fi
if [ "$SUITE" = datacheck ]; then   # CPU: every dataset the evals suite reads loads; counts and one prompt each
  python3 - <<'EOF'
import sys
sys.path.insert(0, "scripts")
from kvq import data, evaluate
import calibrate
for t, n in (("humaneval", None), ("mmlu", 3000), ("ceval", None), ("gpqa", None)):
    rows = data.load(t, n)
    print("[data]", t, len(rows), "answers:", sorted({str(r.get("answer"))[:1] for r in rows})[:6],
          repr(data.messages(t, rows[0])[-1]["content"][-240:]))
for k, n in (("aime", 128), ("chat", 512)):
    m, mt = calibrate.calib_prompts(k, n)
    print("[calib]", k, len(m), "max_tokens", mt, repr(m[0][-1]["content"][:160]))
for s in ("推理如下。\nAnswer: C", "所以答案是 B。\nAnswer：B", "Answer: (D)"):
    print("[choice]", repr(s), evaluate.choice_pred(s))
EOF
fi
if [ "$SUITE" = evals ] || [ "$SUITE" = mmlu_o1 ]; then
  # mmlu_o1 ARM: noise control, MMLU again with the prompts shuffled (--order-seed 1: same inputs, other batches),
  # label <arm>_o1; c8_aime / c8_chat reuse the scales evals wrote to /cache
  # Accuracy beyond GSM8K and 32k NLL, non-thinking (user, 11-24, through the forked session; only 30B, 235B not
  # run). ARM = bf16 | c8_math | c8_aime | c8_chat | w4a8 | w4a8c8, one A100-80GB each.
  # c8_math is the C8 scales of every earlier run (GSM8K train, 512 questions); c8_aime / c8_chat calibrate first,
  # on the BF16 model: 128 past AIME problems (2015-2023, thinking, 3584 tokens) or 512 UltraChat first user turns.
  # w4a8 / w4a8c8 are the QDA round 1 whole-model W4A8 variant and its own C8 scales (46-v033-accqda).
  # Tasks as the 7B ext_evals.sh: HumanEval (1024 tokens), MMLU 3000 sampled with seed 0 (1024), C-Eval val
  # (1024), GPQA-Diamond 8 samples at temperature 0.6 (2048); GSM8K (eval_wa.py, 5-shot strict as 44-v033-moe4)
  # only for c8_aime / c8_chat, the other four have it already (44-v033-moe4, 46-v033-accqda).
  ARM=$2
  export KVQ_THINKING=0
  G='"gpu_memory_utilization":0.92'
  QA8=/cache/ckpt/moe_qda1_w4pc_a8attn
  SQ=/cache/scales/qwen3-30b-a3b-moe_qda1_w4pc-a8/math_per_channel_rope_pair.safetensors
  HUM='"moe_backend":"humming","linear_backend":"humming"'
  HUMENV='VLLM_HUMMING_INPUT_QUANT_CONFIG={"dtype":"int8"}'
  c8env() { E=(--env KVQ_SCALES=$1 --env KVQ_CFG=B_channel_qgroup32 --env KVQ_KERNEL=cuda); }
  case $ARM in
    bf16)   MODEL=$M; E=(); L="{$G}" ;;
    c8_math) MODEL=$M; c8env $SC; L="{$C8,$G}" ;;
    c8_aime|c8_chat)
      K=${ARM#c8_}; N=512; TH=0
      if [ "$SUITE" = mmlu_o1 ]; then
        MODEL=$M; c8env /cache/scales/qwen3-30b-a3b/${K}_per_channel_rope_pair.safetensors; L="{$C8,$G}"
      else
        if [ $K = aime ]; then N=128; TH=1; fi
        KVQ_THINKING=$TH python3 scripts/calibrate.py --model $M --tag qwen3-30b-a3b --calib $K --n $N \
          > $OUT/calib_$K.log 2>&1 || { echo "CALIB FAILED: $K"; tail -20 $OUT/calib_$K.log; exit 1; }
        grep -E "^\[calib|tokens|WARNING" $OUT/calib_$K.log | grep -v "Processed prompts" | cut -c1-200 | tail -4
        SK=/cache/scales/qwen3-30b-a3b/${K}_per_channel_rope_pair.safetensors
        python3 scripts/compare_scales.py $SC $SK math_vs_$K | tail -3
        mkdir -p $OUT/scales && cp $SK $OUT/scales/
        MODEL=$M; c8env $SK; L="{$C8,$G}"
        env KVQ_SCALES=$SK KVQ_CFG=B_channel_qgroup32 KVQ_KERNEL=cuda python3 scripts/eval_wa.py --model $M \
          --label $ARM --tasks gsm8k --llm "{$C8}" > $OUT/log_${ARM}_gsm8k.txt 2>&1 || echo "GSM8K FAILED"
        grep -E "\[eval\]|Traceback|Error" $OUT/log_${ARM}_gsm8k.txt | grep -v "Processed prompts" | cut -c1-200 | tail -4
      fi ;;
    w4a8|w4a8c8|w4a16)
      F=$(python3 -c "import vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.\
compressed_tensors_moe_wna16 as m; print(m.__file__)")
      sed -i 's/assert weight_quant.strategy == "group"/pass  # dropped by ext_30b.sh, test only/' $F
      MODEL=$QA8
      if [ $ARM = w4a16 ]; then
        # The QDA round-1 checkpoint as built (attention declared W4A16), Humming for MoE and linear layers and no
        # INT8 inputs: the same kernels as w4a8 minus activation quantization, to split W4A8's loss into the 4-bit
        # weights and the INT8 activations (46-v033-accqda's qda_w4a16 ran on Marlin). HumanEval, GPQA, GSM8K only.
        MODEL=/wq/ckpt/moe_qda1_w4pc; E=(); L="{$HUM,$G}"
        python3 scripts/probe_moe.py --model $MODEL --label w4a16 --llm "{$HUM}" > $OUT/probe_w4a16.log 2>&1 \
          || echo "PROBE FAILED"
        grep "^\[probe\]" $OUT/probe_w4a16.log | cut -c1-600
        python3 scripts/eval_wa.py --model $MODEL --label w4a16 --tasks gsm8k --llm "{$HUM}" \
          > $OUT/log_w4a16_gsm8k.txt 2>&1 || echo "GSM8K FAILED"
        grep -E "MoE backend|Using .*Experts|\[eval\]|Traceback|Error" $OUT/log_w4a16_gsm8k.txt | grep -v "Processed prompts" \
          | cut -c1-200 | tail -6
      fi
      if [ $ARM = w4a8c8 ]; then c8env $SQ; E+=(--env "$HUMENV"); L="{$HUM,$C8,$G}"
      elif [ $ARM = w4a8 ]; then E=(--env "$HUMENV"); L="{$HUM,$G}"; fi ;;
    w8a8)
      # Project 5's W8A8 checkpoint (INT8 weights, dynamic per-token INT8 activations; Triton INT8 MoE and CUTLASS
      # linears, as probed in 41-v033-moe2), BF16 KV: HumanEval only, to see whether 8-bit weights keep the code
      # points that the 4-bit weights lose (W4A16 87.20 against BF16 92.68).
      MODEL=/wq/ckpt/moe_w8a8; E=(); L="{$G}"
      python3 scripts/probe_moe.py --model $MODEL --label w8a8 --llm "{}" > $OUT/probe_w8a8.log 2>&1 || echo "PROBE FAILED"
      grep "^\[probe\]" $OUT/probe_w8a8.log | cut -c1-600 ;;
    *) echo "unknown arm $ARM"; exit 1 ;;
  esac
  ev() {  # task [run_eval args...]
    local t=$1; shift
    python3 scripts/run_eval.py --model $MODEL --label $LABEL --task $t "$@" "${E[@]}" --llm "$L" \
      > $OUT/log_${LABEL}_$t.txt 2>&1 || echo "EVAL FAILED: $t"
    grep -E '^ "(accuracy|unparsed|truncated|wall_s|gen_tokens)"|Traceback|Error|KV cache size|backend' \
      $OUT/log_${LABEL}_$t.txt | grep -v "Processed prompts" | cut -c1-200 | tail -8
  }
  if [ "$SUITE" = mmlu_o1 ]; then
    LABEL=${ARM}_o1
    ev mmlu --n 3000 --max-tokens 1024 --order-seed 1
  elif [ $ARM = w4a16 ]; then
    LABEL=$ARM
    ev humaneval --max-tokens 1024
    ev gpqa --samples 8 --temperature 0.6 --max-tokens 2048
  elif [ $ARM = w8a8 ]; then
    LABEL=$ARM
    ev humaneval --max-tokens 1024
  else
    LABEL=$ARM
    ev humaneval --max-tokens 1024
    ev mmlu --n 3000 --max-tokens 1024
    ev ceval --max-tokens 1024
    ev gpqa --samples 8 --temperature 0.6 --max-tokens 2048
  fi
fi

# --- Step 23: the first round's C8 study, repeated on Qwen3-30B-A3B (user, 11-24: "补跑吧，都在 30B 上测一遍"), so every
# step of the write-up has 30B evidence: KV analysis, dynamic vs static, the static scale variants at long positions,
# and PP2 / prefix caching / chunked prefill. Non-thinking throughout, as the math calibration.
#   refs       A100:1  BF16 greedy GSM8K 1319 (1024 tokens) and AIME24 (3584 tokens, fits eval_nll's 4096) answers,
#                      the teacher-forcing references, kept in /cache/refs/qwen3-30b-a3b; the GSM8K run is also the
#                      TP1 BF16 baseline of compat2
#   kvstudy    A100:1  stage 2: capture_kv.py (AIME24 + GSM8K 200 answers, decode dumps of layers 0/12/24/36/47 at
#                      1536 keys) and analyze_kv.py; stage 4: int8_error_table.py (dynamic A / B at each granularity) and
#                      static_error_table.py on those dumps; eval_long_kv.py (clip fraction and error by position of each
#                      static scales file) on a 32k wikitext document and on 30B's own thinking AIME24 answers
#   nll        A100:1  short teacher-forced NLL on the refs: BF16, the PyTorch reference (KVQ_ATTN=ref, eager), dynamic
#                      INT8 at each granularity (KVQ_ATTN=<cfg>, eager), and the static CUDA path with the RoPE-pair,
#                      plain per-channel max and smooth-K scales, default routing and every row on the decode kernel
#   longscales A100:1  32k teacher-forced NLL (eval_long_nll.py) of BF16 and the three static scale variants
#   compat1    A100:1  prefix caching and chunked prefill (check_cache_paths.py; NLL with 512-token chunks), and the
#                      TP1 C8 GSM8K 1319 baseline of compat2
#   compat2    A100:2  TP2 and PP2 with C8: short NLL and GSM8K 1319 against BF16 run the same way
T30=qwen3-30b-a3b
R30=/cache/refs/$T30
S30=/cache/scales/$T30
REFS30="$R30/eval_fa2_gsm8k.jsonl $R30/eval_fa2_aime24.jsonl"
G92='"gpu_memory_utilization":0.92'
cfg30() {  # static configuration label -> env (scales file, q layout), CUDA kernels
  case $1 in
    pair_g32) echo "--env KVQ_SCALES=$S30/math_per_channel_rope_pair.safetensors --env KVQ_CFG=B_channel_qgroup32 --env KVQ_KERNEL=cuda" ;;
    max_g32) echo "--env KVQ_SCALES=$S30/math_per_channel_max.safetensors --env KVQ_CFG=B_channel_qgroup32 --env KVQ_KERNEL=cuda" ;;
    smooth_row) echo "--env KVQ_SCALES=$S30/math_per_channel_max_smooth.safetensors --env KVQ_CFG=B_channel_smooth --env KVQ_KERNEL=cuda" ;;
    *) echo "unknown configuration $1" >&2; exit 1 ;;
  esac
}
step() {  # label command...: run, keep the log, print the result lines
  local label=$1; shift
  "$@" > $OUT/log_$label.txt 2>&1 || echo "FAILED: $label"
  grep -E '^\{"label"|^\[|"accuracy"|mean_nll|Traceback|Error' $OUT/log_$label.txt | grep -v "Processed prompts" \
    | cut -c1-260 | tail -6
}
longkv_chain() {  # long reasoning text: the R1-distill AIME answers on the volume (eval_long_nll.py's default chains)
  step longkv_chain python3 scripts/eval_long_kv.py --model $M --tag $T30 --calib math --label chain \
    --text-jsonl /cache/refs/r1-distill-qwen-7b/eval_r1_bf16_aime24.jsonl
}
if [ "$SUITE" = refs ]; then
  export KVQ_THINKING=0
  step refs_gsm8k python3 scripts/run_eval.py --model $M --label fa2 --task gsm8k --max-tokens 1024 --llm "{$G92}"
  step refs_aime24 python3 scripts/run_eval.py --model $M --label fa2 --task aime24 --max-tokens 3584 --max-model-len 4096 \
    --llm "{$G92}"
  mkdir -p $R30 && cp $OUT/eval_fa2_gsm8k.jsonl $OUT/eval_fa2_aime24.jsonl $R30/ && ls -la $R30
fi
if [ "$SUITE" = kvstudy ]; then
  export KVQ_THINKING=0
  step capture env KVQ_DUMP_AT_SEQLEN=1536 KVQ_DUMP_LAYERS=0,12,24,36,47 python3 scripts/capture_kv.py --model $M --tag $T30
  step analyze python3 scripts/analyze_kv.py --tag $T30
  step errtab_dynamic env KVQ_DUMP_TAGS=$T30 python3 scripts/int8_error_table.py
  step errtab_static python3 scripts/static_error_table.py --tag $T30
  step longkv_wikitext python3 scripts/eval_long_kv.py --model $M --tag $T30 --calib math --label wikitext
  longkv_chain
fi
if [ "$SUITE" = longkvchain ]; then  # the chain half of kvstudy alone (results/ is not mounted in the container)
  longkv_chain
fi
if [ "$SUITE" = nll ]; then
  export KVQ_THINKING=0
  step nll_fa2 python3 scripts/eval_nll.py --model $M --refs $REFS30 --label fa2 --llm "{$G92}"
  step nll_ref python3 scripts/eval_nll.py --model $M --refs $REFS30 --label ref --env KVQ_ATTN=ref \
    --llm "{$G92,\"enforce_eager\":true}"
  for c in A_token_head A_head A_channel A_channel_smooth B_channel_qgroup32 B_channel_smooth_qgroup32; do
    step nll_dyn_$c python3 scripts/eval_nll.py --model $M --refs $REFS30 --label dyn_$c --env KVQ_ATTN=$c \
      --llm "{$G92,\"enforce_eager\":true}"
  done
  for c in pair_g32 max_g32 smooth_row; do
    step nll_$c python3 scripts/eval_nll.py --model $M --refs $REFS30 --label $c $(cfg30 $c) --llm "{$C8,$G92}"
    step nll_${c}_allshort python3 scripts/eval_nll.py --model $M --refs $REFS30 --label ${c}_allshort $(cfg30 $c) \
      --env KVQ_SHORT_Q=1000000 --llm "{$C8,$G92,\"enforce_eager\":true}"
  done
fi
if [ "$SUITE" = longscales ]; then
  export KVQ_THINKING=0
  step long_bf16 python3 scripts/eval_long_nll.py --model $M --label bf16
  for c in pair_g32 max_g32 smooth_row; do
    step long_$c python3 scripts/eval_long_nll.py --model $M --label $c $(cfg30 $c) --llm "{$C8}"
  done
  python3 scripts/eval_long_nll.py --compare bf16 pair_g32 max_g32 smooth_row > $OUT/compare.txt 2>&1; tail -40 $OUT/compare.txt
fi
if [ "$SUITE" = compat1 ]; then
  export KVQ_THINKING=0
  for m in plain prefix chunk; do
    step cache_bf16_$m python3 scripts/check_cache_paths.py --model $M --label bf16 --mode $m --llm "{$G92}"
    step cache_int8_$m python3 scripts/check_cache_paths.py --model $M --label int8 --mode $m $(cfg30 pair_g32) \
      --llm "{$C8,$G92}"
  done
  python3 scripts/check_cache_paths.py --compare bf16 int8
  step nll_fa2 python3 scripts/eval_nll.py --model $M --refs $REFS30 --label fa2 --llm "{$G92}"
  step nll_int8 python3 scripts/eval_nll.py --model $M --refs $REFS30 --label int8 $(cfg30 pair_g32) --llm "{$C8,$G92}"
  step nll_fa2_chunk512 python3 scripts/eval_nll.py --model $M --refs $REFS30 --label fa2_chunk512 \
    --llm "{$G92,\"max_num_batched_tokens\":512}"
  step nll_int8_chunk512 python3 scripts/eval_nll.py --model $M --refs $REFS30 --label int8_chunk512 $(cfg30 pair_g32) \
    --llm "{$C8,$G92,\"max_num_batched_tokens\":512}"
  step gsm8k_int8 python3 scripts/run_eval.py --model $M --label int8 --task gsm8k --max-tokens 1024 $(cfg30 pair_g32) \
    --llm "{$C8,$G92}"
  cp $R30/eval_fa2_gsm8k.jsonl $OUT/eval_fa2_gsm8k.jsonl && summ fa2 int8
fi
if [ "$SUITE" = compat2 ]; then
  export KVQ_THINKING=0
  for par in tp pp; do
    P='"tensor_parallel_size":2'; [ $par = pp ] && P='"pipeline_parallel_size":2'
    step nll_fa2_${par}2 python3 scripts/eval_nll.py --model $M --refs $REFS30 --label fa2_${par}2 --llm "{$P}"
    step nll_int8_${par}2 python3 scripts/eval_nll.py --model $M --refs $REFS30 --label int8_${par}2 $(cfg30 pair_g32) \
      --llm "{$C8,$P}"
    step gsm8k_fa2_${par}2 python3 scripts/run_eval.py --model $M --label fa2_${par}2 --task gsm8k --max-tokens 1024 \
      --llm "{$P}"
    step gsm8k_int8_${par}2 python3 scripts/run_eval.py --model $M --label int8_${par}2 --task gsm8k --max-tokens 1024 \
      $(cfg30 pair_g32) --llm "{$C8,$P}"
    summ fa2_${par}2 int8_${par}2
  done
fi
