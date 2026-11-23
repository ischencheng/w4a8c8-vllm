"""Stage 7 (CUDA): the CUDA kernels and the long-query path against the PyTorch references."""
import pytest
import torch
from conftest import CASES, DUMPS, make_static, outlier_channels, random_paged_case, record, segm_buffers, to_int8

from kvq import cuda_kernels as ck
from kvq import quant
from kvq.int8_ref import Cfg, paged_static_attention, with_
from kvq.ref_attn import compare

SCALE = 128 ** -0.5
CFG32 = Cfg(smooth_k=True, p_tile=32)            # the CUDA kernel quantizes P per 32-token chunk


def reference(st, per_channel=True):
    cfg = CFG32 if per_channel else Cfg(smooth_k=True, p_tile=32, k_gran="per_head", v_gran="per_head")
    return paged_static_attention(cfg, st, cache_is_int8=True, short_q=ck.SHORT_Q)


def short_rows(cu, limit=ck.SHORT_Q):
    """Token mask of the requests the INT8 kernel handles."""
    q_lens = (cu[1:] - cu[:-1]).long()
    return torch.repeat_interleave(q_lens <= limit, q_lens)


HEAD_DIMS = [128, 64, 80, 96, 256]


@pytest.mark.parametrize("D", HEAD_DIMS)
@pytest.mark.parametrize("per_channel", [True, False])
def test_quant_cache_matches_torch(per_channel, D):
    g = torch.Generator(device="cuda").manual_seed(0)
    T, H, nb, bs = 200, 4, 64, 16
    key = torch.randn(T + 8, H, D, generator=g, device="cuda").to(torch.bfloat16) * 5   # +8 padded rows
    value = torch.randn(T + 8, H, D, generator=g, device="cuda").to(torch.bfloat16)
    slots = torch.randperm(nb * bs, generator=g, device="cuda")[:T].long()
    slots[::17] = -1
    kv = torch.zeros(nb, H, bs, 2 * D, dtype=torch.int8, device="cuda")  # vLLM's logical layout
    kc, vc = kv.transpose(1, 2).split(D, dim=-1)
    st = make_static(key[:T, None], value[:T, None], per_channel)
    ck.quant_reshape_and_cache(key, value, kc, vc, slots, st)
    ok = slots >= 0
    ref_k, ref_v = torch.zeros_like(kc), torch.zeros_like(vc)
    ref_k[slots[ok] // bs, slots[ok] % bs] = quant.quantize(key[:T][ok].float() - st["k_mu"], st["k_scale"])
    ref_v[slots[ok] // bs, slots[ok] % bs] = quant.quantize(value[:T][ok], st["v_scale"])
    assert torch.equal(kc, ref_k) and torch.equal(vc, ref_v)


@pytest.mark.parametrize("D,group", [(D, D) for D in HEAD_DIMS] + [(D, 32) for D in HEAD_DIMS if D % 32 == 0])
def test_quant_q_matches_torch(D, group):
    g = torch.Generator(device="cuda").manual_seed(1)
    q = torch.randn(37, 28, D, generator=g, device="cuda").to(torch.bfloat16)
    ks = torch.rand(4, D, generator=g, device="cuda") + 0.01
    qi, qs = ck.quant_q(q, ks, group)
    qf = (q.float().reshape(37, 4, 7, D) * ks[None, :, None, :]).reshape(37, 28, D // group, group)
    s = quant.scale_from_absmax(qf.abs().amax(-1, keepdim=True))
    assert torch.allclose(qs, s[..., 0])
    # The kernel divides by 127 (IEEE); the reference scale can be 1 ulp off, which flips the rounding of
    # values sitting on a .5 tie (D 80: one element of 82880, x/s = 38.500004). Allow only those.
    ref, got = quant.quantize(qf, s), qi.reshape(37, 28, -1, group)
    bad = got != ref
    frac = (qf / s).abs().frac()
    assert ((got.int() - ref.int()).abs() <= 1).all() and ((frac[bad] - 0.5).abs() < 1e-4).all(), int(bad.sum())


@pytest.mark.parametrize("shape", [(28, 4, 128), (12, 2, 128), (32, 8, 128), (16, 1, 128), (14, 2, 64), (16, 4, 64),
                                   (14, 2, 256), (8, 8, 256), (16, 16, 80), (12, 2, 80), (32, 32, 96), (12, 4, 96)])
@pytest.mark.parametrize("case", ["decode", "short"])
@pytest.mark.parametrize("variant", ["single", "segments", "per_head"])
def test_short_queries_match_ref(shape, case, variant):
    """Decode and short multi-token queries (causal inside the request, several m tiles when q_len * G > 16),
    head_dim 64 / 80 / 96 / 128 / 256 (q heads, kv heads, head_dim); "segments" adds the split-KV reduce."""
    hq, hkv, d = shape
    q_lens, seq_lens = CASES[case]
    q, k, v, cu, sl, bt = random_paged_case(hq, hkv, q_lens, seq_lens, head_dim=d, scale=3.0)
    st = make_static(k, v, per_channel=variant != "per_head")
    kq, vq = to_int8(k, v, st)
    ref = reference(st, variant != "per_head")(q, kq, vq, cu, sl, bt, d ** -0.5)
    out = ck.decode_attention(q, kq, vq, torch.empty_like(q), cu, sl, bt, d ** -0.5, st,
                              segm=segm_buffers(q.shape[0], hq, D=d) if variant == "segments" else None,
                              max_query_len=max(q_lens))
    err = compare(ref, out)
    record("cuda_short", heads=shape, case=case, variant=variant, **err)
    assert err["rel_l2"] < 5e-3


@pytest.mark.parametrize("shape", [(28, 4, 128), (12, 2, 128), (16, 1, 128), (14, 2, 64), (8, 8, 256), (16, 16, 80),
                                   (12, 4, 96)])
@pytest.mark.parametrize("case", ["decode", "short"])
@pytest.mark.parametrize("variant", ["single", "segments"])
def test_q_group_matches_ref(shape, case, variant):
    """q_group=32 (one q scale per 32 channels) against the group32 reference, on K with outlier channels:
    the kernel must match the group reference much closer than the per-row one (D 80: a 16-channel last group)."""
    hq, hkv, d = shape
    q_lens, seq_lens = CASES[case]
    q, k, v, cu, sl, bt = random_paged_case(hq, hkv, q_lens, seq_lens, head_dim=d, scale=3.0)
    k = outlier_channels(k)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    args = (q, kq, vq, cu, sl, bt, d ** -0.5)
    ref_g = paged_static_attention(with_(CFG32, q_gran="group32"), st, cache_is_int8=True, short_q=ck.SHORT_Q)(*args)
    ref_r = reference(st)(*args)
    out = ck.decode_attention(q, kq, vq, torch.empty_like(q), cu, sl, bt, d ** -0.5, st,
                              segm=segm_buffers(q.shape[0], hq, D=d) if variant == "segments" else None,
                              max_query_len=max(q_lens), q_group=32)
    row = ck.decode_attention(q, kq, vq, torch.empty_like(q), cu, sl, bt, d ** -0.5, st, max_query_len=max(q_lens))
    res = {"vs_group_ref": compare(ref_g, out)["rel_l2"], "vs_row_ref": compare(ref_r, out)["rel_l2"],
           "row_kernel_vs_row_ref": compare(ref_r, row)["rel_l2"],
           "row_ref_vs_group_ref": compare(ref_g, ref_r)["rel_l2"]}
    record("cuda_q_group", heads=shape, case=case, variant=variant, **res)
    assert res["vs_group_ref"] < 2e-3 and res["row_kernel_vs_row_ref"] < 5e-3
    assert res["vs_row_ref"] > 4 * res["vs_group_ref"]


def test_q_group_needs_per_channel_scales():
    q, k, v, cu, sl, bt = random_paged_case(28, 4, *CASES["decode"], scale=3.0)
    st = make_static(k, v, per_channel=False)
    kq, vq = to_int8(k, v, st)
    with pytest.raises(RuntimeError, match="per-channel"):
        ck.decode_attention(q, kq, vq, torch.empty_like(q), cu, sl, bt, SCALE, st, q_group=32)


def test_short_kernel_leaves_long_requests_alone():
    q, k, v, cu, sl, bt = random_paged_case(28, 4, *CASES["mixed"], scale=3.0)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    out = torch.full_like(q, 7.0)
    ck.decode_attention(q, kq, vq, out, cu, sl, bt, SCALE, st, max_query_len=int((cu[1:] - cu[:-1]).max()))
    short = short_rows(cu)
    assert (out[~short] == 7.0).all() and not (out[short] == 7.0).any()


def test_plan_long_page_table(monkeypatch):
    monkeypatch.setattr(ck, "LONG_PATH", "fa2")   # the temporary-cache page table exists on that path only
    cu = torch.tensor([0, 1, 13, 14, 314], dtype=torch.int32)        # q_lens 1, 12, 1, 300
    sl = torch.tensor([50, 40, 9, 330], dtype=torch.int32)
    plan = ck.plan_long(cu, sl, 16)
    assert plan.max_seqlen_k == 330 and plan.has_short
    assert plan.src_req.tolist() == [1] * 3 + [3] * 21 and plan.src_j.tolist() == list(range(3)) + list(range(21))
    assert plan.block_table[1, :3].tolist() == [0, 1, 2] and plan.block_table[3, :21].tolist() == list(range(3, 24))
    # FlashAttention reads the page table up to the end of a 256-token KV tile past the last key
    assert plan.block_table.shape[1] * 16 >= 330 + 256 and not plan.block_table[3, 21:].any()
    assert ck.plan_long(torch.tensor([0, 1, 9]), torch.tensor([5, 8]), 16) is None   # q_len 8 is short


@pytest.mark.parametrize("long_path", ["int8", "fa2"])   # head sizes without a prefill kernel take fa2
@pytest.mark.parametrize("shape", [(28, 4, 128), (12, 2, 128), (14, 2, 64), (8, 8, 256), (16, 16, 80), (12, 4, 96)])
@pytest.mark.parametrize("case", ["mixed", "prefill", "serving"])
@pytest.mark.parametrize("per_channel", [True, False])
def test_mixed_batch_matches_ref(shape, case, per_channel, long_path, monkeypatch):
    """Whole batch the way the backend runs it: long requests on the prefill kernel (or dequantize +
    FlashAttention), short ones on the decode kernel. The reference dequantizes for long rows
    (implementation A); tests/test_prefill_kernel.py checks the prefill kernel against its own numerics."""
    monkeypatch.setattr(ck, "LONG_PATH", long_path)
    hq, hkv, d = shape
    q_lens, seq_lens = CASES[case]
    q, k, v, cu, sl, bt = random_paged_case(hq, hkv, q_lens, seq_lens, head_dim=d, scale=3.0)
    st = make_static(k, v, per_channel=per_channel)
    kq, vq = to_int8(k, v, st)
    ref = reference(st, per_channel)(q, kq, vq, cu, sl, bt, d ** -0.5)
    plan = ck.plan_long(cu.cpu(), sl.cpu(), kq.shape[1], head_dim=d)
    assert plan is not None and plan.has_short == (case != "prefill")
    assert plan.path == (long_path if d in ck.PREFILL_HEAD_DIMS else "fa2")
    out = ck.paged_attention(q, kq, vq, torch.empty_like(q), cu, sl, bt, max(q_lens), d ** -0.5, st, plan)
    short = short_rows(cu)
    res = {"all": compare(ref, out)["rel_l2"], "long": compare(ref[~short], out[~short])["rel_l2"]}
    if short.any():
        res["short"] = compare(ref[short], out[short])["rel_l2"]
    record("cuda_mixed", heads=shape, case=case, per_channel=per_channel, long_path=plan.path, **res)
    # long rows vs bf16 attention on dequantized K/V; the prefill kernel's int8 q' adds its rounding
    assert res["long"] < (1e-2 if plan.path == "fa2" else 5e-2) and res.get("short", 0) < 5e-3


@pytest.mark.parametrize("case", ["mixed", "serving"])
def test_mixed_batch_q_group(case, monkeypatch):
    """The backend's whole-batch call with q_group=32 on both kernels (prefill: int8 QK; decode), outlier K:
    every row against implementation B with group32 q (prefill rows with unquantized P, as that kernel)."""
    monkeypatch.setattr(ck, "LONG_PATH", "int8")
    q_lens, seq_lens = CASES[case]
    q, k, v, cu, sl, bt = random_paged_case(28, 4, q_lens, seq_lens, scale=3.0)
    k = outlier_channels(k)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    args = (q, kq, vq, cu, sl, bt, SCALE)
    short = short_rows(cu)
    ref_s = paged_static_attention(with_(CFG32, q_gran="group32"), st, cache_is_int8=True, short_q=10 ** 6)(*args)
    ref_l = paged_static_attention(with_(CFG32, q_gran="group32", p_quant="none"), st, cache_is_int8=True,
                                   short_q=10 ** 6)(*args)
    plan = ck.plan_long(cu.cpu(), sl.cpu(), kq.shape[1], head_dim=128)
    out = ck.paged_attention(q, kq, vq, torch.empty_like(q), cu, sl, bt, max(q_lens), SCALE, st, plan, q_group=32)
    res = {"short": compare(ref_s[short], out[short])["rel_l2"], "long": compare(ref_l[~short], out[~short])["rel_l2"]}
    record("cuda_mixed_q_group", case=case, **res)
    assert res["short"] < 2e-3 and res["long"] < 3e-3


@pytest.mark.parametrize("long_path", ["int8", "fa2"])
def test_long_path_uses_gpu_lengths(long_path, monkeypatch):
    """vLLM's host-side lengths can be upper bounds (async spec decode counts every draft as accepted):
    the plan may copy extra pages or misorder the work, but the kernels must use the exact GPU lengths."""
    monkeypatch.setattr(ck, "LONG_PATH", long_path)
    q_lens, seq_lens = CASES["mixed"]
    q, k, v, cu, sl, bt = random_paged_case(28, 4, q_lens, seq_lens, scale=3.0)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    ref = reference(st)(q, kq, vq, cu, sl, bt, SCALE)
    bt = torch.cat([bt, bt[:, :1].expand(-1, 2)], 1)                # vLLM's tables are wider than the request
    plan = ck.plan_long(cu.cpu(), (sl + 5).cpu(), kq.shape[1])      # optimistic host lengths
    out = ck.paged_attention(q, kq, vq, torch.empty_like(q), cu, sl, bt, max(q_lens), SCALE, st, plan)
    assert compare(ref, out)["rel_l2"] < (1e-2 if long_path == "fa2" else 5e-2)


def test_cuda_decode_on_real_dumps(dump):
    name, d = dump
    st = make_static(d["k_cache"], d["v_cache"], block_table=d["block_table"], seq_lens=d["seq_lens"])
    kq, vq = to_int8(d["k_cache"], d["v_cache"], st)
    args = (d["cu_seqlens_q"], d["seq_lens"], d["block_table"])
    sc = d["softmax_scale"].item()
    ref = paged_static_attention(CFG32, st, cache_is_int8=True)(d["q"], kq, vq, *args, sc)
    out = ck.decode_attention(d["q"], kq, vq, torch.empty_like(d["q"]), *args, sc, st)
    res = {"vs_ref": compare(ref, out)["rel_l2"], "vs_fa2": compare(d["output"], out)["rel_l2"]}
    record("cuda_decode_dump", case=name, **res)
    assert res["vs_ref"] < 5e-3
