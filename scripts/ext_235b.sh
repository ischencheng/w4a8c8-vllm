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
