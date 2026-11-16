#!/bin/bash
# Part of the native int8_per_token_head investigation: pure-decode TPOT + a decode-step trace per arm,
# 128 x 4k on one GPU. FA2 bf16, vLLM Triton backend with bf16 and with int8_per_token_head, ours.
set -x
S=/cache/scales/qwen2.5-7b/math_per_channel_max_smooth.safetensors
A="--batch ${1:-128} --ctx ${2:-4096}"
python3 scripts/profile_native.py --label fa2_bf16 $A
python3 scripts/profile_native.py --label triton_bf16 $A --llm '{"attention_config":{"backend":"TRITON_ATTN"}}'
python3 scripts/profile_native.py --label vllm_int8_pth $A \
  --llm '{"kv_cache_dtype":"int8_per_token_head","attention_config":{"backend":"TRITON_ATTN"}}'
python3 scripts/profile_native.py --label ours_int8 $A --env KVQ_SCALES=$S --env KVQ_CFG=B_channel_smooth \
  --env KVQ_KERNEL=cuda --llm '{"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}}'
ls -la /tmp/out/trace_*
