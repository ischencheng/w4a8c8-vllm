"""k_pe carries RoPE: a static per-channel scale from short calibration can be exceeded once a pair has turned
further; one absmax per pair, sqrt(m_a^2 + m_b^2), bounds the pair at every angle."""
import torch

from kvq import mla, quant


def rotate_interleaved(x, theta):
    a, b = x[:, 0::2], x[:, 1::2]
    return torch.stack([a * theta.cos() - b * theta.sin(), a * theta.sin() + b * theta.cos()], -1).reshape(x.shape)


def test_pair_absmax_bounds_every_rotation():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, 64, generator=g) * (torch.rand(64, generator=g) * 5 + 0.1)  # calibration rows
    m = x.abs().amax(0)
    rot = rotate_interleaved(x, torch.rand(200, 32, generator=g) * 6.3)  # the same rows at other positions
    assert (rot.abs() <= mla.rope_pair_absmax(m, "interleaved") * (1 + 1e-6)).all()
    assert (rot.abs() > m * (1 + 1e-3)).any()  # per-channel absmax alone clips some of them


def test_pair_layouts():
    m = torch.arange(1.0, 65.0)
    inter = mla.rope_pair_absmax(m, "interleaved")
    assert torch.allclose(inter[:2], torch.full((2,), (1.0 + 4.0) ** 0.5))
    neox = mla.rope_pair_absmax(m, "neox")
    assert torch.allclose(neox[[0, 32]], torch.full((2,), (1.0 + 33.0 ** 2) ** 0.5))


def test_with_rope_pair_scales_touches_only_kpe():
    st = {"3|c_scale": torch.rand(512) + 0.01, "3|c_mu": torch.randn(512), "3|kpe_scale": torch.rand(64) + 0.01}
    out = mla.with_rope_pair_scales(st)
    assert torch.equal(out["3|c_scale"], st["3|c_scale"]) and torch.equal(out["3|c_mu"], st["3|c_mu"])
    want = quant.scale_from_absmax(mla.rope_pair_absmax(st["3|kpe_scale"] * quant.QMAX))
    torch.testing.assert_close(out["3|kpe_scale"], want)
    assert (out["3|kpe_scale"] >= st["3|kpe_scale"]).all()
