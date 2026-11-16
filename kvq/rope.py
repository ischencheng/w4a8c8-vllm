"""Which K channels RoPE rotates together, so a static K scale can hold at every position.

RoPE rotates channel pairs of each K head by `position * theta_i`. A rotation keeps a pair's norm,
so a bound on the pair's norm taken at short positions also bounds both channels at any position
(kvq.scales.from_stats_rope_pair). That needs the pairing:
  * NeoX style (rotate_half, vLLM is_neox_style=True): pairs (i, i + rotary_dim/2);
  * GPT-J style (interleaved, is_neox_style=False): pairs (2i, 2i+1);
  * partial rotary: only the first rotary_dim channels of a head rotate, the rest never move.

Source: the Hugging Face model config (transformers.AutoConfig), read the way vLLM 0.32.0 builds its
RotaryEmbedding (get_rope in vllm/model_executor/layers/rotary_embedding/__init__.py and
patch_rope_parameters in vllm/transformers_utils/config.py):
  * head_dim = config.head_dim, else hidden_size // num_attention_heads;
  * rotary_dim = rope_parameters["rope_dim"], else config.rotary_dim (GPT-J), else
    int(head_dim * partial_rotary_factor) where the factor is the first of partial_rotary_factor,
    rotary_pct, rotary_emb_fraction or rope_parameters["partial_rotary_factor"], else head_dim;
  * style: vLLM hard-codes it per model class, so it comes from the model_type: INTERLEAVED lists the
    types whose vLLM class passes is_neox_style=False; everything else is NeoX.
MLA models (config.kv_lora_rank) return None: their cache holds a latent, not per-head rotated K.
runtime_layout() reads the same three numbers off the RotaryEmbedding of a loaded vLLM model, which
scripts/check_rope_layout.py and scripts/calibrate.py use to check the config-derived layout.
"""

# model_type -> how vLLM 0.32.0 picks the style, for the classes that do not use NeoX.
INTERLEAVED = {
    "gptj": "gpt_j.py: is_neox_style=False",
    "cohere": "commandr.py: is_neox_style=False",
    "cohere2": "commandr.py: is_neox_style=False",
    "glm4": "glm4.py: is_neox_style=False",
    "ernie4_5": "ernie45.py: sets rotary_emb.is_neox_style = False",
    "ernie4_5_moe": "ernie45_moe.py: is_neox_style=False",
}


# RotaryEmbedding classes without an is_neox_style attribute whose constructor rejects any other style.
NEOX_ONLY = {"Phi3LongRoPEScaledRotaryEmbedding": "phi3_long_rope_scaled_rope.py: raises unless is_neox_style"}


def _get(cfg, name, default=None):
    v = cfg.get(name, default) if isinstance(cfg, dict) else getattr(cfg, name, default)
    return default if v is None else v


def layout_from_config(cfg):
    """{"style": "neox" | "gptj", "rotary_dim", "head_dim"} of a HF config (object or dict), or None for MLA."""
    if _get(cfg, "kv_lora_rank") is not None:
        return None
    model_type = _get(cfg, "model_type", "")
    head_dim = _get(cfg, "head_dim") or _get(cfg, "hidden_size") // _get(cfg, "num_attention_heads")
    rope = _get(cfg, "rope_parameters") or {}
    if not isinstance(rope, dict) or any(isinstance(v, dict) for v in rope.values()):
        rope = {}  # per-layer-type rope parameters (e.g. sliding / full): not handled here
    rotary_dim = rope.get("rope_dim") or _get(cfg, "rotary_dim")
    if model_type == "chatglm":  # chatglm.py: partial_rotary_factor 0.5, interleaved unless original_rope=False
        rotary_dim = head_dim // 2
    if not rotary_dim:
        factor = next((f for f in (_get(cfg, "partial_rotary_factor"), _get(cfg, "rotary_pct"),
                                   _get(cfg, "rotary_emb_fraction"), rope.get("partial_rotary_factor"))
                       if f is not None), 1.0)
        rotary_dim = int(head_dim * factor)
    if model_type == "chatglm":
        style = "gptj" if _get(cfg, "original_rope", True) else "neox"
    else:
        style = "gptj" if model_type in INTERLEAVED else "neox"
    assert rotary_dim % 2 == 0 and 0 < rotary_dim <= head_dim, (model_type, rotary_dim, head_dim)
    return {"style": style, "rotary_dim": int(rotary_dim), "head_dim": int(head_dim)}


def runtime_layout(worker=None):
    """The layout of the first RotaryEmbedding in this worker's loaded model (collective_rpc target)."""
    model = None
    for get in (lambda w: w.get_model(), lambda w: w.model_runner.get_model(), lambda w: w.model_runner.model):
        try:
            model = get(worker)
            break
        except Exception:  # noqa: BLE001 - the accessor differs between runners
            continue
    if model is None:
        return None
    for m in model.modules():
        if not (hasattr(m, "head_size") and hasattr(m, "rotary_dim")):
            continue
        if hasattr(m, "is_neox_style"):
            style = "neox" if m.is_neox_style else "gptj"
        elif type(m).__name__ in NEOX_ONLY:
            style = "neox"
        else:
            style = None
        return {"style": style, "rotary_dim": int(m.rotary_dim), "head_dim": int(m.head_size),
                "class": type(m).__name__}
    return None
