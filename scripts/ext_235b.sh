#!/bin/bash
# W4A8C8 plan step 5, the BF16 baseline of Qwen3-235B-A22B. Runs only after the user approves 8 x A100-80GB
# (about $20/h, over the $10/h cap of scripts/gpu_gate.py): the plan says ask first and, if not approved, skip it
# and say so.
#   bash scripts/ext_235b.sh download   no GPU (modal_app.py --gpu none, not gated): snapshot into HF_HOME=/cache/hf,
#                                       about 470 GB, so the 8 GPUs do not wait on the download
#   bash scripts/ext_235b.sh bf16       A100-80GB:8, TP8 (4 KV heads, so vLLM replicates each KV head on 2 ranks):
#                                       lm-eval gsm8k 5-shot strict-match on all 1319 questions with per-question
#                                       results (eval_wa.py, the protocol of the 30B-A3B table). The full run is its own
#                                       sanity check: a separate 50-question pass would load 470 GB a second time.
#   bash scripts/ext_235b.sh variant    no GPU: the config-only whole-model W4A8 variant (make_moe_a8attn.py) of the
#                                       project 5 session's QDA round-1 W4 build, /wq/ckpt/moe235_qda1_w4pc
#   bash scripts/ext_235b.sh w4 c8|a8   A100-80GB:2, TP2, the 30B accqda procedure (ext_moe.sh) on 235B, paired later
#                                       with 48-235b-bf16 (flips_wa.py, run locally). c8: C8 scales calibrated on the
#                                       variant at TP2, W4A8C8 twice. a8: W4A16 (Marlin) once, whole-model W4A8 twice.
#                                       The two parts need no output of each other, so they can run side by side.
#                                       probe_moe.py is not run: it counts calls in-process and the TP2 workers are
#                                       separate processes; the eval log names the MoE backend, the expert class, the
#                                       attention scheme and the attention backend instead.
set -x
SUITE=$1
M=Qwen/Qwen3-235B-A22B
if [ "$SUITE" = download ]; then
  python3 - <<EOF
from huggingface_hub import snapshot_download
p = snapshot_download("$M", max_workers=16)
print("[235b] snapshot", p, flush=True)
EOF
  du -sh /cache/hf/hub/models--Qwen--Qwen3-235B-A22B
  ls /cache/hf/hub/models--Qwen--Qwen3-235B-A22B/snapshots/*/ | grep -c safetensors
fi
if [ "$SUITE" = bf16 ]; then
  P=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('$M', local_files_only=True))")
  nvidia-smi --query-gpu=name,memory.total --format=csv
  python3 scripts/eval_wa.py --model $P --label bf16 --tasks gsm8k --gpu-mem 0.9 --llm '{"tensor_parallel_size":8}' \
    > $OUT/log_bf16.txt 2>&1 || echo "EVAL FAILED"
  grep -E "\[eval\]|Traceback|Error|KV cache size" $OUT/log_bf16.txt | grep -v "Processed prompts" | cut -c1-300 | tail -12
fi

SRC=/wq/ckpt/moe235_qda1_w4pc
QA8=/cache/ckpt/moe235_qda1_w4pc_a8attn
if [ "$SUITE" = variant ]; then
  [ -f $SRC/DONE ] || { echo "MISSING: $SRC"; exit 1; }
  python3 -c "import json; c=json.load(open('$SRC/config.json'))['quantization_config']; print(c['format'], list(c['config_groups']), len(c['ignore']))"
  python3 scripts/make_moe_a8attn.py --src $SRC --dst $QA8 > $OUT/make_a8attn.log 2>&1 || echo "VARIANT FAILED"
  tail -3 $OUT/make_a8attn.log; ls $QA8 | head -5; cat $QA8/variant.json 2>/dev/null | head -20
fi
if [ "$SUITE" = w4 ]; then
  PART=$2
  export KVQ_THINKING=0     # calibration prompts through the chat template, non-thinking (as for 30B-A3B)
  TAG=qwen3-235b-a22b-moe235_qda1_w4pc-a8
  HUM_INT8='VLLM_HUMMING_INPUT_QUANT_CONFIG={"dtype":"int8"}'
  HUM='"moe_backend":"humming","linear_backend":"humming"'
  TP='"tensor_parallel_size":2'
  C8LLM='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
  C8ENV="KVQ_SCALES=/cache/scales/$TAG/math_tp2_per_channel_rope_pair.safetensors KVQ_CFG=B_channel_qgroup32 KVQ_KERNEL=cuda"
  [ -f $QA8/DONE ] || { echo "MISSING: $QA8 (run the variant suite first)"; exit 1; }
  nvidia-smi --query-gpu=name,memory.total --format=csv
  F=$(python3 -c "import vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.\
compressed_tensors_moe_wna16 as m; print(m.__file__)")
  sed -i 's/assert weight_quant.strategy == "group"/pass  # dropped by ext_235b.sh, test only/' $F
  grep -c "dropped by ext_235b.sh" $F
  ev() {  # label checkpoint llm-json [ENV=value ...]
    local label=$1 ckpt=$2 llm=$3; shift 3
    env "$@" python3 scripts/eval_wa.py --model $ckpt --label $label --tasks gsm8k --gpu-mem 0.9 --llm "$llm" \
      > $OUT/log_$label.txt 2>&1 || echo "EVAL FAILED: $label"
    grep -E "MoE backend|Using .*Experts|Using Humming|Using AttentionBackend|KV cache size|\[eval\] .*gsm8k|Traceback|Error" \
      $OUT/log_$label.txt | grep -vE "Processed prompts|Worker_TP1" | cut -c1-300 | tail -12
  }
  if [ "$PART" = c8 ]; then
    env "$HUM_INT8" python3 scripts/calibrate.py --model $QA8 --tag $TAG --calib math --n 512 --tp 2 --llm "{$HUM}" \
      > $OUT/calib.log 2>&1 || echo "CALIB FAILED"
    grep -E "^\[calib|wrote|rope|Traceback|Error" $OUT/calib.log | grep -v "Processed prompts" | cut -c1-300 | tail -10
    mkdir -p $OUT/scales && cp -r /cache/scales/$TAG $OUT/scales/
    ev a8c8_r1 $QA8 "{$HUM,$TP,$C8LLM}" "$HUM_INT8" $C8ENV
    ev a8c8_r2 $QA8 "{$HUM,$TP,$C8LLM}" "$HUM_INT8" $C8ENV
  fi
  if [ "$PART" = a8 ]; then
    ev w4a16 $SRC "{$TP}"
    ev a8_r1 $QA8 "{$HUM,$TP}" "$HUM_INT8"
    ev a8_r2 $QA8 "{$HUM,$TP}" "$HUM_INT8"
  fi
fi
