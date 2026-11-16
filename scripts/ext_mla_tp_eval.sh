#!/bin/bash
# MLA (DeepSeek-V2-Lite-Chat) INT8 latent cache under TP=2 and PP=2, 2 x A100. The cache is fake-quantized at
# write time with static per-channel scales (plain, k_pe bf16), as in ext_mla.sh. Arms per layout: bf16, int8
# with the single-GPU scales, and (TP=2) int8 with the scales calibrated under TP=2 (ext_mla_tp_calib.sh).
set -x
M=deepseek-ai/DeepSeek-V2-Lite-Chat
D=/cache/mla/dsv2-lite
BASE='"trust_remote_code":true,"attention_config":{"backend":"TRITON_MLA"},"enforce_eager":true'
fq() { echo "--env KVQ_MLA=fakequant --env KVQ_MLA_SCALES=$D/$1.safetensors --env KVQ_MLA_ROPE=0"; }

# TP=2: GSM8K accuracy, flips against bf16 TP=2, and teacher-forced NLL of the bf16 TP=2 answers
LLM="{$BASE,\"tensor_parallel_size\":2}"
python3 scripts/run_eval.py --model $M --label tp2_bf16 --task gsm8k --max-tokens 1024 --llm "$LLM"
python3 scripts/run_eval.py --model $M --label tp2_bf16 --task aime24 --max-tokens 2048 --llm "$LLM"
REFS="$OUT/eval_tp2_bf16_gsm8k.jsonl $OUT/eval_tp2_bf16_aime24.jsonl"
python3 scripts/eval_nll.py --model $M --refs $REFS --label tp2_bf16 --llm "$LLM"
for v in "tp2_int8_1gpuscales scales" "tp2_int8_tp2scales scales_math_tp2"; do
  set -- $v
  python3 scripts/run_eval.py --model $M --label $1 --task gsm8k --max-tokens 1024 $(fq $2) --llm "$LLM"
  python3 scripts/compare_runs.py $OUT/eval_tp2_bf16_gsm8k.jsonl $OUT/eval_$1_gsm8k.jsonl > $OUT/compare_tp2_bf16_$1.json
  python3 scripts/eval_nll.py --model $M --refs $REFS --label $1 $(fq $2) --llm "$LLM"
done

# PP=2: the fake-quant hook must look up each layer's scales by its global index on both stages
LLM="{$BASE,\"pipeline_parallel_size\":2}"
python3 scripts/run_eval.py --model $M --label pp2_bf16 --task gsm8k --max-tokens 1024 --llm "$LLM"
python3 scripts/run_eval.py --model $M --label pp2_int8_1gpuscales --task gsm8k --max-tokens 1024 $(fq scales) --llm "$LLM"
python3 scripts/compare_runs.py $OUT/eval_pp2_bf16_gsm8k.jsonl $OUT/eval_pp2_int8_1gpuscales_gsm8k.jsonl \
  > $OUT/compare_pp2_bf16_pp2_int8_1gpuscales.json

# One GPU, batch composition only (max_num_seqs 256 -> 32): how far apart the scales of the same prompts get
# without any change of layout, next to the TP / PP / DP text calibrations of ext_mla_tp_calib.sh.
python3 scripts/mla_capture.py --calib text --max-num-seqs 32
python3 scripts/compare_scales.py $D/scales_text.safetensors $D/scales_text_seqs32.safetensors text_seqs32
