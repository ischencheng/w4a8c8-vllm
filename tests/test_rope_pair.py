"""RoPE-pair K scales (kvq.scales.from_stats_rope_pair, kvq.rope): calibrated at short positions, they
must hold at every position for NeoX, GPT-J and partial rotary, and merge like the other variants."""
import pytest
import torch

from kvq import capture, quant, rope, scales

H = 2


def rotate(x, pos, rotary_dim, style, base=10000.0):
    """Apply RoPE to x [T, H, D] at positions pos [T] (the first rotary_dim channels)."""
    half = rotary_dim // 2
    inv = base ** (-torch.arange(half, dtype=torch.float64) * 2 / rotary_dim)
    ang = pos.double()[:, None] * inv[None]                       # [T, half]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]       # [T, 1, half]
    out = x.double().clone()
    r = out[..., :rotary_dim]
    if style == "neox":
        a, b = r[..., :half].clone(), r[..., half:].clone()
        r[..., :half], r[..., half:] = a * cos - b * sin, b * cos + a * sin
    else:
        a, b = r[..., 0::2].clone(), r[..., 1::2].clone()
        r[..., 0::2], r[..., 1::2] = a * cos - b * sin, b * cos + a * sin
    return out.float()


def pre_rope_k(n, d, seed=0):
    """Pre-RoPE K with Qwen-like constant per-channel offsets (the k bias) plus noise."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, H, d, generator=g) + torch.randn(H, d, generator=g) * 8


def calibrate(k_short):
    capture.STATE.update(stats={}, samples={}, dumps={})
    capture._record("layer", k_short, torch.randn_like(k_short))
    return capture.snapshot()["stats"]["layer"]


def clipped(k, scale):
    return (k.abs() / scale > quant.QMAX + 0.5).float().mean().item()


@pytest.mark.parametrize("style,d,rotary_dim", [("neox", 64, 64), ("gptj", 64, 64), ("neox", 80, 20),
                                                ("gptj", 128, 64)])
def test_pair_bound_holds_at_long_positions(style, d, rotary_dim):
    k = pre_rope_k(512, d)
    st = calibrate(rotate(k, torch.arange(512), rotary_dim, style))          # calibration: positions < 512
    pair = scales.from_stats_rope_pair(st, rotary_dim, style)["k_scale"]
    plain = quant.scale_from_absmax(st["k_absmax"].float())
    g = torch.Generator().manual_seed(1)
    far = rotate(k, torch.randint(0, 200_000, (512,), generator=g), rotary_dim, style)  # same values, anywhere
    assert clipped(far, pair) == 0.0
    assert clipped(far, plain) > 0.001  # without the pairing the short calibration does clip
    # channels that do not rotate keep their own per-channel max
    torch.testing.assert_close(pair[..., rotary_dim:], plain[..., rotary_dim:], rtol=0, atol=0)


@pytest.mark.parametrize("style", ["neox", "gptj"])
def test_pair_layout(style):
    m = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]])
    out = scales.rope_pair_absmax(m, 8, style)
    if style == "neox":  # (0,4) (1,5) (2,6) (3,7)
        pairs = [(0, 4), (1, 5), (2, 6), (3, 7)]
    else:                # (0,1) (2,3) (4,5) (6,7)
        pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    for i, j in pairs:
        b = (m[0, i] ** 2 + m[0, j] ** 2).sqrt()
        assert out[0, i] == b and out[0, j] == b
    assert out[0, 8] == 9.0 and out[0, 9] == 10.0  # past rotary_dim: unchanged


def test_pair_bound_correctly_rounded():
    """float64 then one rounding: the float32 bound is the correctly rounded sqrt on any CPU."""
    import math
    import struct

    g = torch.Generator().manual_seed(3)
    m = torch.rand(4, 64, generator=g) * 30
    out = scales.rope_pair_absmax(m, 64, "neox")
    f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]  # noqa: E731
    for h in range(4):
        for i in range(32):
            exact = f32(math.sqrt(float(m[h, i]) ** 2 + float(m[h, i + 32]) ** 2))
            assert out[h, i].item() == exact and out[h, i + 32].item() == exact


def test_no_smooth_and_merge_ranks():
    """The variant comes from merged stats: splitting heads over TP ranks and tokens over DP replicas,
    then merge_ranks, gives the same scales as one pass; and it never carries a k_mu."""
    k = rotate(pre_rope_k(600, 32), torch.arange(600), 32, "neox")
    v = torch.randn_like(k)
    capture.STATE.update(stats={}, samples={}, dumps={})
    capture._record("layer", k, v)
    full = scales.from_stats_rope_pair(capture.snapshot()["stats"]["layer"], 32)
    recs = []
    for dp, tok in enumerate((slice(0, 250), slice(250, 600))):
        for tp in range(2):
            capture.STATE.update(stats={}, samples={}, dumps={})
            capture._record("layer", k[tok][:, tp:tp + 1], v[tok][:, tp:tp + 1])
            recs.append({**capture.snapshot(), "tp_rank": tp, "tp_size": 2, "dp_rank": dp, "dp_size": 2})
    stats, _ = scales.merge_ranks(recs, num_kv_heads=H)
    merged = scales.from_stats_rope_pair(stats["layer"], 32)
    assert merged.keys() == {"k_scale", "v_scale"}
    for key in merged:
        assert torch.equal(merged[key], full[key]), key


# HF configs (the fields layout_from_config reads), as published for each model.
CONFIGS = {
    "Qwen/Qwen2.5-7B-Instruct": ({"model_type": "qwen2", "hidden_size": 3584, "num_attention_heads": 28},
                                 ("neox", 128, 128)),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": ({"model_type": "qwen2", "hidden_size": 3584,
                                                 "num_attention_heads": 28}, ("neox", 128, 128)),
    "tiiuae/Falcon3-7B-Instruct": ({"model_type": "llama", "hidden_size": 3072, "num_attention_heads": 12,
                                    "head_dim": 256}, ("neox", 256, 256)),
    "microsoft/Phi-3.5-mini-instruct": ({"model_type": "phi3", "hidden_size": 3072, "num_attention_heads": 32},
                                        ("neox", 96, 96)),
    "stabilityai/stablelm-3b-4e1t": ({"model_type": "stablelm", "hidden_size": 2560, "num_attention_heads": 32,
                                      "partial_rotary_factor": 0.25}, ("neox", 20, 80)),
    "EleutherAI/gpt-j-6b": ({"model_type": "gptj", "n_embd": 4096, "hidden_size": 4096, "num_attention_heads": 16,
                             "rotary_dim": 64}, ("gptj", 64, 256)),
    "THUDM/GLM-4-9B-0414": ({"model_type": "glm4", "hidden_size": 4096, "num_attention_heads": 32, "head_dim": 128,
                             "partial_rotary_factor": 0.5}, ("gptj", 64, 128)),
}


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_layout_from_config(name):
    cfg, (style, rotary_dim, head_dim) = CONFIGS[name]
    assert rope.layout_from_config(cfg) == {"style": style, "rotary_dim": rotary_dim, "head_dim": head_dim}


def test_layout_mla_is_none():
    assert rope.layout_from_config({"model_type": "deepseek_v2", "kv_lora_rank": 512, "hidden_size": 2048,
                                    "num_attention_heads": 16}) is None
