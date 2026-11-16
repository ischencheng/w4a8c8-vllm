# The project's default int8 configuration, sourced by the scripts that run it ("ours"):
# RoPE-pair K scales without smooth-K (math_per_channel_rope_pair + KVQ_CFG=B_channel), the default since
# the long-context check in docs/ext/evals.md. KVQ_VARIANT=smooth selects the earlier default,
# math_per_channel_max_smooth + B_channel_smooth (results measured before the switch used it).
# KVQ_TAG picks another calibrated model (default qwen2.5-7b).
TAG=${KVQ_TAG:-qwen2.5-7b}
if [ "${KVQ_VARIANT:-pair}" = smooth ]; then
  S=/cache/scales/$TAG/math_per_channel_max_smooth.safetensors
  CFG=B_channel_smooth
else
  S=/cache/scales/$TAG/math_per_channel_rope_pair.safetensors
  CFG=B_channel
fi
INT8='"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}'
OURS="--env KVQ_SCALES=$S --env KVQ_KERNEL=cuda --env KVQ_CFG=$CFG"
