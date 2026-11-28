"""vLLM general plugin entry point (patches/install_plugin_stub.sh installs it).

vLLM calls register() in every process it starts, before the model is built,
so this is where we patch or register things that must exist in the workers.
EngineArgs.__post_init__ loads general plugins before CacheConfig validates
kv_cache_dtype, so the dtype registered here is known by then.
"""
import os


def _register_kv_cache_dtype():
    """kv_cache_dtype="int8_static" through vLLM 0.33's handler registry (vllm/config/cache.py),
    in place of the 0.32 source patch: the handler appends the name to KV_CACHE_DTYPES (config and
    CLI validation), injects torch.int8 into STR_DTYPE_TO_TORCH_DTYPE (the cache is allocated at one
    byte per element) and answers get_kv_quant_mode() with CUSTOM, so is_quantized_kv_cache() holds
    and no generic per-token-head / fp8 path picks the layer up. In 0.33 CUSTOM has the same value
    as OCTAVE_K3V4 (IntEnum alias), which only the ROCm Octave backend looks at."""
    import torch
    from vllm.config.cache import get_kv_cache_dtype_handler, register_kv_cache_dtype
    from vllm.v1.kv_cache_interface import KVQuantMode

    if get_kv_cache_dtype_handler("int8_static") is not None:
        return  # register() can run more than once in one process

    @register_kv_cache_dtype("int8_static")
    class Int8StaticKVCacheDType:
        name = "int8_static"

        def torch_dtype(self):
            return torch.int8

        def quant_mode(self):
            return KVQuantMode.CUSTOM


def register():
    # Registering by class path does not import the backend module here.
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    _register_kv_cache_dtype()
    register_backend(AttentionBackendEnum.CUSTOM, "kvq.vllm_int8.backend.Int8StaticBackend")
    if os.environ.get("KVQ_CAPTURE") == "1":
        from kvq import capture

        capture.install()
    if os.environ.get("KVQ_ATTN"):
        from kvq import override

        override.install()
    if os.environ.get("KVQ_MLA"):
        from kvq import mla

        mla.install()
