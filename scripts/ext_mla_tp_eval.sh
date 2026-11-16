#!/bin/bash
# MLA (DeepSeek-V2-Lite-Chat) INT8 latent cache under TP=2 and PP=2, 2 x A100. The cache is fake-quantized at
# write time with static per-channel scales (plain, k_pe bf16), as in ext_mla.sh. Arms per layout: bf16, int8
# with the single-GPU scales, and (TP=2) int8 with the scales calibrated under TP=2 (ext_mla_tp_calib.sh).
set -x
M=deepseek-ai/DeepSeek-V2-Lite-Chat
D=/cache/mla/dsv2-lite
BASE='"trust_remote_code":true,"attention_config":{"backend":"TRITON_MLA"},"enforce_eager":true'
fq() { echo "--env KVQ_MLA=fakequant --env KVQ_MLA_SCALES=$D/$1.safetensors --env KVQ_MLA_ROPE=0"; }
# A crashed TP rank can leave the other rank's worker alive: it keeps ~70 GB of its GPU (every later engine fails
# to start) and the job's stdout (the run never ends). So every step has a timeout and is followed by clean().
T="timeout -k 30 1500"
clean() {
  python3 - <<'PY'
import os, signal
me = {os.getpid(), os.getppid()}
for p in os.listdir("/proc"):
    if not p.isdigit() or int(p) in me:
        continue
    try:
        cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        continue
    if "VLLM::" in cmd or "spawn_main" in cmd or "multiprocessing.resource_tracker" in cmd:
        print("clean: kill", p, cmd[:80], flush=True)
        os.kill(int(p), signal.SIGKILL)
PY
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
}

# TP=2: GSM8K accuracy, flips against bf16 TP=2, and teacher-forced NLL of the bf16 TP=2 answers
LLM="{$BASE,\"tensor_parallel_size\":2}"
# fail fast: the fake-quant hook on both TP ranks (it once read its scales on cuda:0 from rank 1)
$T python3 scripts/run_eval.py --model $M --label tp2_smoke --task gsm8k --n 50 --max-tokens 1024 $(fq scales) --llm "$LLM"
clean
[ -f $OUT/eval_tp2_smoke_gsm8k.json ] || { echo "TP=2 fake-quant smoke failed"; exit 1; }
$T python3 scripts/run_eval.py --model $M --label tp2_bf16 --task gsm8k --max-tokens 1024 --llm "$LLM"
clean
$T python3 scripts/run_eval.py --model $M --label tp2_bf16 --task aime24 --max-tokens 2048 --llm "$LLM"
clean
REFS="$OUT/eval_tp2_bf16_gsm8k.jsonl $OUT/eval_tp2_bf16_aime24.jsonl"
$T python3 scripts/eval_nll.py --model $M --refs $REFS --label tp2_bf16 --llm "$LLM"
clean
for v in "tp2_int8_1gpuscales scales" "tp2_int8_tp2scales scales_math_tp2"; do
  set -- $v
  $T python3 scripts/run_eval.py --model $M --label $1 --task gsm8k --max-tokens 1024 $(fq $2) --llm "$LLM"
  clean
  python3 scripts/compare_runs.py $OUT/eval_tp2_bf16_gsm8k.jsonl $OUT/eval_$1_gsm8k.jsonl > $OUT/compare_tp2_bf16_$1.json
  $T python3 scripts/eval_nll.py --model $M --refs $REFS --label $1 $(fq $2) --llm "$LLM"
  clean
done

# PP=2: the fake-quant hook must look up each layer's scales by its global index on both stages
LLM="{$BASE,\"pipeline_parallel_size\":2}"
$T python3 scripts/run_eval.py --model $M --label pp2_bf16 --task gsm8k --max-tokens 1024 --llm "$LLM"
clean
$T python3 scripts/run_eval.py --model $M --label pp2_int8_1gpuscales --task gsm8k --max-tokens 1024 $(fq scales) --llm "$LLM"
clean
python3 scripts/compare_runs.py $OUT/eval_pp2_bf16_gsm8k.jsonl $OUT/eval_pp2_int8_1gpuscales_gsm8k.jsonl \
  > $OUT/compare_pp2_bf16_pp2_int8_1gpuscales.json

