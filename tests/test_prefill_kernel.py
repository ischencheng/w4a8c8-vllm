"""The prefill kernel (kvq/cuda/int8_prefill.cu): long queries straight on the INT8 paged cache."""
import pytest
import torch
from conftest import CASES, make_static, outlier_channels, random_paged_case, record, to_int8

from kvq import cuda_kernels as ck
from kvq.int8_ref import Cfg, attend_dequant, attend_int8
from kvq.ref_attn import compare, run_paged

# Numerics of the two variants: q' = q * s_k quantized per (token, head) for i8, kept in floating point
# for f16; P is not quantized in either (fp16 into the PV mma).
# i8g: int8 QK with one q scale per 32 channels (q_group=32).
CFGS = {"i8": Cfg(smooth_k=True, p_quant="none"), "f16": Cfg(smooth_k=True, q_gran="none", p_quant="none"),
        "i8g": Cfg(smooth_k=True, p_quant="none", q_gran="group32")}

CASES_LONG = {
    **{k: CASES[k] for k in ("mixed", "prefill", "serving")},
    # chunked prefill: query chunks behind cached prefixes, chunk lengths not multiples of anything
    "chunked": ([64, 300, 17, 9, 129], [564, 333, 1017, 9, 2177]),
}


def ref_long(st, variant):
    """Reference for the long rows (all rows of the batch are computed with the prefill numerics)."""
    ks, vs = st["k_scale"][None, None], st["v_scale"][None, None]
    cfg = CFGS[variant]

    def fn(q, kq, vq, cu, sl, bt, scale):
        attend = lambda qb, k, v, mask, valid: attend_int8(qb, k, ks, v, vs, mask, scale, cfg)
        return run_paged(attend, q, kq, vq, cu, sl, bt)

    return fn


def ref_dequant(st):
    """Implementation A (the earlier long path: dequantize, bf16 attention)."""
    ks, vs = st["k_scale"][None, None], st["v_scale"][None, None]

    def fn(q, kq, vq, cu, sl, bt, scale):
        attend = lambda qb, k, v, mask, valid: attend_dequant(qb, k, ks, v, vs, mask, scale)
        return run_paged(attend, q, kq, vq, cu, sl, bt)

    return fn


def long_rows(cu):
    q_lens = (cu[1:] - cu[:-1]).long()
    return torch.repeat_interleave(q_lens > ck.SHORT_Q, q_lens)


def run(q, kq, vq, cu, sl, bt, st, variant, nw, out=None, host_seq=None, mt=2):
    plan = ck.plan_long(cu.cpu(), (sl if host_seq is None else host_seq).cpu(), kq.shape[1])
    out = torch.zeros_like(q) if out is None else out
    ck.prefill_attention(q, kq, vq, out, cu, sl, bt, plan, q.shape[-1] ** -0.5, st, qk=variant[:3].rstrip("g"),
                         nw=nw, mt=mt, q_group=32 if variant == "i8g" else 0)
    return out


@pytest.mark.parametrize("shape", [(28, 4, 128), (12, 2, 128), (32, 8, 128), (16, 1, 128), (8, 8, 128),
                                   (14, 2, 64), (16, 4, 64)])
@pytest.mark.parametrize("case", list(CASES_LONG))
@pytest.mark.parametrize("variant", ["i8", "f16", "i8g"])
@pytest.mark.parametrize("nw,mt", [(4, 1), (4, 2), (8, 1), (8, 2)])
def test_prefill_matches_ref(shape, case, variant, nw, mt):
    """(q heads, kv heads, head_dim): GQA 7, 6, 4, 16 and MHA; head_dim 128 and 64; 16 * nw * mt rows a CTA."""
    hq, hkv, d = shape
    q_lens, seq_lens = CASES_LONG[case]
    q, k, v, cu, sl, bt = random_paged_case(hq, hkv, q_lens, seq_lens, head_dim=d, scale=3.0, seed=hq + d)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    out = run(q, kq, vq, cu, sl, bt, st, variant, nw, mt=mt)
    lr = long_rows(cu)
    ref = ref_long(st, variant)(q, kq, vq, cu, sl, bt, d ** -0.5)[lr]
    deq = ref_dequant(st)(q, kq, vq, cu, sl, bt, d ** -0.5)[lr]
    res = {"vs_ref": compare(ref, out[lr])["rel_l2"], "vs_dequant": compare(deq, out[lr])["rel_l2"],
           "nan": bool(out.isnan().any())}
    record("prefill", heads=shape, case=case, variant=variant, nw=nw, mt=mt, **res)
    assert not res["nan"]
    # vs implementation A: the int8 rounding of q' moves the scores of these peaked random rows
    assert res["vs_ref"] < 3e-3 and res["vs_dequant"] < (1e-2 if variant == "f16" else 5e-2)


@pytest.mark.parametrize("shape", [(28, 4, 128), (16, 1, 128), (14, 2, 64)])
@pytest.mark.parametrize("case", ["prefill", "chunked"])
@pytest.mark.parametrize("nw,mt", [(4, 1), (8, 2)])
def test_prefill_q_group_outliers(shape, case, nw, mt):
    """Outlier K channels: with q_group=32 the kernel follows the group32 reference, not the per-row one,
    and lands closer to the dequantized (implementation A) attention than one q scale per row (the groups that
    hold an outlier channel keep its large step: 2 of 4 groups at D 128, both at D 64)."""
    hq, hkv, d = shape
    q, k, v, cu, sl, bt = random_paged_case(hq, hkv, *CASES_LONG[case], head_dim=d, scale=3.0, seed=hq + d)
    k = outlier_channels(k)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    lr = long_rows(cu)
    out_g = run(q, kq, vq, cu, sl, bt, st, "i8g", nw, mt=mt)[lr]
    out_r = run(q, kq, vq, cu, sl, bt, st, "i8", nw, mt=mt)[lr]
    ref_g = ref_long(st, "i8g")(q, kq, vq, cu, sl, bt, d ** -0.5)[lr]
    ref_r = ref_long(st, "i8")(q, kq, vq, cu, sl, bt, d ** -0.5)[lr]
    deq = ref_dequant(st)(q, kq, vq, cu, sl, bt, d ** -0.5)[lr]
    res = {"vs_group_ref": compare(ref_g, out_g)["rel_l2"], "vs_row_ref": compare(ref_r, out_g)["rel_l2"],
           "row_vs_row_ref": compare(ref_r, out_r)["rel_l2"], "group_vs_dequant": compare(deq, out_g)["rel_l2"],
           "row_vs_dequant": compare(deq, out_r)["rel_l2"]}
    record("prefill_q_group", heads=shape, case=case, nw=nw, mt=mt, **res)
    assert res["vs_group_ref"] < 3e-3 and res["row_vs_row_ref"] < 3e-3
    assert res["vs_row_ref"] > 4 * res["vs_group_ref"] and res["group_vs_dequant"] < res["row_vs_dequant"]


@pytest.mark.parametrize("variant", ["i8", "f16"])
@pytest.mark.parametrize("per_channel", [True, False])
def test_prefill_per_head_scales(variant, per_channel):
    """Per-head scales are broadcast to per-channel ones for the kernel."""
    q, k, v, cu, sl, bt = random_paged_case(28, 4, *CASES_LONG["chunked"], scale=3.0)
    st = make_static(k, v, per_channel=per_channel)
    kq, vq = to_int8(k, v, st)
    out = run(q, kq, vq, cu, sl, bt, dict(st), variant, 4)
    lr = long_rows(cu)
    ref = ref_long(st, variant)(q, kq, vq, cu, sl, bt, 128 ** -0.5)[lr]
    assert compare(ref, out[lr])["rel_l2"] < 3e-3


@pytest.mark.parametrize("block_size", [16, 32, 64, 128])
def test_prefill_block_sizes(block_size):
    q, k, v, cu, sl, bt = random_paged_case(28, 4, [700, 40], [2500, 40], block_size=block_size, scale=3.0)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    bt = torch.cat([bt, torch.full_like(bt[:, :3], 10 ** 6)], 1)   # entries past a request's pages are never read
    out = run(q, kq, vq, cu, sl, bt, st, "i8", 4)
    ref = ref_long(st, "i8")(q, kq, vq, cu, sl, bt[:, :-3], 128 ** -0.5)
    assert compare(ref, out)["rel_l2"] < 3e-3


def test_prefill_leaves_short_rows_alone():
    q, k, v, cu, sl, bt = random_paged_case(28, 4, *CASES["mixed"], scale=3.0)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    out = run(q, kq, vq, cu, sl, bt, st, "i8", 4, out=torch.full_like(q, 7.0))
    lr = long_rows(cu)
    assert (out[~lr] == 7.0).all() and not (out[lr] == 7.0).any()


def test_prefill_uses_gpu_lengths():
    """Host lengths that are upper bounds only reorder the work; keys come from the GPU lengths."""
    q, k, v, cu, sl, bt = random_paged_case(28, 4, *CASES_LONG["chunked"], scale=3.0)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    bt = torch.cat([bt, bt[:, :1].expand(-1, 2)], 1)
    out = run(q, kq, vq, cu, sl, bt, st, "i8", 4, host_seq=sl + 40)
    lr = long_rows(cu)
    ref = ref_long(st, "i8")(q, kq, vq, cu, sl, bt, 128 ** -0.5)[lr]
    assert compare(ref, out[lr])["rel_l2"] < 3e-3


def test_prefill_long_sequence():
    """A 4k-token chunk behind a 4k prefix: 450 row blocks, 128 key tiles for the last ones."""
    q, k, v, cu, sl, bt = random_paged_case(28, 4, [4096], [8192], scale=3.0)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    out = run(q, kq, vq, cu, sl, bt, st, "i8", 4)
    ref = ref_long(st, "i8")(q, kq, vq, cu, sl, bt, 128 ** -0.5)
    err = compare(ref, out)
    record("prefill_long", **err)
    assert err["rel_l2"] < 3e-3


def test_work_list_covers_every_block_once():
    cu = torch.tensor([0, 1, 300, 301, 1301, 1309, 1409], dtype=torch.int32)  # q_lens 1, 299, 1, 1000, 8, 100
    sl = torch.tensor([10, 299, 50, 3000, 8, 100], dtype=torch.int32)
    plan = ck.plan_long(cu, sl, 16)
    for G, bm in [(7, 64), (1, 128), (4, 64)]:
        w = plan.work(G, bm, "cpu").numpy()
        expect = {(r, b) for r, n in [(1, 299), (3, 1000), (5, 100)] for b in range(-(-n * G // bm))}
        assert {tuple(x) for x in w.tolist()} == expect and len(w) == len(expect)
        keys = [int(sl[r]) - int(cu[r + 1] - cu[r]) + 1 + min(int(cu[r + 1] - cu[r]) - 1, (b * bm + bm - 1) // G)
                for r, b in w.tolist()]
        assert keys == sorted(keys, reverse=True)
