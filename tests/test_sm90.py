"""The Hopper kernel (kvq/cuda/int8_sm90.cu): every variant against the PyTorch reference and against
the sm_80 kernel, on the cases the CUDA tests use plus page sizes above 16, long contexts and the
device-side split choice. Runs only on an sm_90 GPU."""
import pytest
import torch
from conftest import CASES, make_static, outlier_channels, random_paged_case, record, segm_buffers, to_int8

from kvq import cuda_kernels as ck
from kvq.int8_ref import Cfg, paged_static_attention, with_
from kvq.ref_attn import compare

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                                reason="needs an sm_90 GPU")
CFG32 = Cfg(smooth_k=True, p_tile=32)


def run_sm90(cfg, q, kq, vq, cu, sl, bt, st, d, segm=None, min_ch=8, max_query_len=1, q_group=0):
    out = torch.full_like(q, float("nan"))
    so, sm, ss = segm if segm is not None else (None, None, None)
    ck.ext_sm90().int8_decode_attention(q, kq, vq, out, cu, sl, bt, st["k_scale"], st["v_scale"], d ** -0.5,
                                        so, sm, ss, max_query_len, ck.SHORT_Q, cfg, min_ch, q_group=q_group)
    return out


def run_sm80(q, kq, vq, cu, sl, bt, st, d, segm=None, max_query_len=1, q_group=0):
    out = torch.empty_like(q)
    so, sm, ss = segm if segm is not None else (None, None, None)
    ck.ext().int8_decode_attention(q, kq, vq, out, cu, sl, bt, st["k_scale"], st["v_scale"], d ** -0.5, so, sm, ss,
                                   max_query_len, ck.SHORT_Q, q_group=q_group)
    return out


@pytest.mark.parametrize("cfg", [0, 1, 2, 3, 4, 10, 20, 100, 1100])
@pytest.mark.parametrize("shape", [(28, 4, 128), (12, 2, 128), (32, 8, 128), (16, 1, 128), (14, 2, 64), (16, 4, 64)])
@pytest.mark.parametrize("case", ["decode", "short"])
@pytest.mark.parametrize("variant", ["single", "segments", "per_head"])
def test_sm90_matches_ref(cfg, shape, case, variant):
    hq, hkv, d = shape
    q_lens, seq_lens = CASES[case]
    q, k, v, cu, sl, bt = random_paged_case(hq, hkv, q_lens, seq_lens, head_dim=d, scale=3.0)
    st = make_static(k, v, per_channel=variant != "per_head")
    kq, vq = to_int8(k, v, st)
    cfgr = CFG32 if variant != "per_head" else Cfg(smooth_k=True, p_tile=32, k_gran="per_head", v_gran="per_head")
    ref = paged_static_attention(cfgr, st, cache_is_int8=True, short_q=ck.SHORT_Q)(q, kq, vq, cu, sl, bt, d ** -0.5)
    segm = segm_buffers(q.shape[0], hq, D=d) if variant == "segments" else None
    out = run_sm90(cfg, q, kq, vq, cu, sl, bt, st, d, segm, min_ch=2, max_query_len=max(q_lens))
    old = run_sm80(q, kq, vq, cu, sl, bt, st, d, segm, max_query_len=max(q_lens))
    err, err_old = compare(ref, out), compare(ref, old)
    record("sm90_short", cfg=cfg, heads=shape, case=case, variant=variant, **err, rel_l2_sm80=err_old["rel_l2"])
    assert not out.isnan().any()
    assert err["rel_l2"] < 5e-3
    assert err["rel_l2"] < 1.5 * err_old["rel_l2"] + 1e-4


@pytest.mark.parametrize("cfg", [0, 1, 3, 4, 100, 1100])   # the mma.sync variants (q groups have no wgmma path)
@pytest.mark.parametrize("shape", [(28, 4, 128), (12, 2, 128), (32, 8, 128), (14, 2, 64), (16, 4, 64)])
@pytest.mark.parametrize("case", ["decode", "short"])
@pytest.mark.parametrize("variant", ["single", "segments"])
def test_sm90_q_group(cfg, shape, case, variant):
    """q_group=32 on outlier K: against the group32 reference, the sm_80 kernel's q_group path, and clearly
    away from the per-row reference."""
    hq, hkv, d = shape
    q_lens, seq_lens = CASES[case]
    q, k, v, cu, sl, bt = random_paged_case(hq, hkv, q_lens, seq_lens, head_dim=d, scale=3.0)
    k = outlier_channels(k)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    args = (q, kq, vq, cu, sl, bt, d ** -0.5)
    ref_g = paged_static_attention(with_(CFG32, q_gran="group32"), st, cache_is_int8=True, short_q=ck.SHORT_Q)(*args)
    ref_r = paged_static_attention(CFG32, st, cache_is_int8=True, short_q=ck.SHORT_Q)(*args)
    segm = segm_buffers(q.shape[0], hq, D=d) if variant == "segments" else None
    out = run_sm90(cfg, q, kq, vq, cu, sl, bt, st, d, segm, min_ch=2, max_query_len=max(q_lens), q_group=32)
    old = run_sm80(q, kq, vq, cu, sl, bt, st, d, segm, max_query_len=max(q_lens), q_group=32)
    res = {"vs_group_ref": compare(ref_g, out)["rel_l2"], "vs_row_ref": compare(ref_r, out)["rel_l2"],
           "sm80_vs_group_ref": compare(ref_g, old)["rel_l2"]}
    record("sm90_q_group", cfg=cfg, heads=shape, case=case, variant=variant, **res)
    assert not out.isnan().any()
    assert res["vs_group_ref"] < 2e-3 and res["vs_group_ref"] < 1.5 * res["sm80_vs_group_ref"] + 1e-4
    assert res["vs_row_ref"] > 4 * res["vs_group_ref"]


def test_sm90_q_group_refuses_wgmma():
    q, k, v, cu, sl, bt = random_paged_case(28, 4, *CASES["decode"], scale=3.0)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    with pytest.raises(RuntimeError, match="mma.sync"):
        run_sm90(2, q, kq, vq, cu, sl, bt, st, 128, q_group=32)


@pytest.mark.parametrize("cfg", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("block_size", [32, 64])
def test_sm90_larger_pages(cfg, block_size):
    q_lens, seq_lens = CASES["short"]
    q, k, v, cu, sl, bt = random_paged_case(28, 4, q_lens, seq_lens, block_size=block_size, scale=3.0)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    ref = paged_static_attention(CFG32, st, cache_is_int8=True, short_q=ck.SHORT_Q)(q, kq, vq, cu, sl, bt, 128 ** -0.5)
    out = run_sm90(cfg, q, kq, vq, cu, sl, bt, st, 128, segm_buffers(q.shape[0], 28), min_ch=2,
                   max_query_len=max(q_lens))
    assert compare(ref, out)["rel_l2"] < 5e-3


@pytest.mark.parametrize("cfg", [0, 2, 3, 4, 100, 200])
@pytest.mark.parametrize("min_ch", [1, 3, 8, 64])
@pytest.mark.parametrize("S", [16, 64])
def test_sm90_split_choice(cfg, min_ch, S):
    """Long and short contexts in one batch: requests split into anywhere from 1 to S segments (some empty)."""
    seq_lens = [1, 31, 33, 95, 4096, 9000, 20000, 130]
    q, k, v, cu, sl, bt = random_paged_case(28, 4, [1] * len(seq_lens), seq_lens, scale=3.0)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    ref = paged_static_attention(CFG32, st, cache_is_int8=True, short_q=ck.SHORT_Q)(q, kq, vq, cu, sl, bt, 128 ** -0.5)
    out = run_sm90(cfg, q, kq, vq, cu, sl, bt, st, 128, segm_buffers(q.shape[0], 28, S=S), min_ch=min_ch)
    err = compare(ref, out)
    record("sm90_split", cfg=cfg, min_ch=min_ch, S=S, **err)
    assert err["rel_l2"] < 5e-3


def test_sm90_leaves_long_requests_alone():
    q, k, v, cu, sl, bt = random_paged_case(28, 4, *CASES["mixed"], scale=3.0)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    out = torch.full_like(q, 7.0)
    ck.decode_attention(q, kq, vq, out, cu, sl, bt, 128 ** -0.5, st, max_query_len=int((cu[1:] - cu[:-1]).max()))
    q_lens = (cu[1:] - cu[:-1]).long()
    short = torch.repeat_interleave(q_lens <= ck.SHORT_Q, q_lens)
    assert (out[~short] == 7.0).all() and not (out[short] == 7.0).any()


def test_dispatch_uses_sm90():
    assert ck.use_sm90(torch.cuda.current_device())


def test_small_batches_keep_sm80_kernel():
    """Below SM90_MIN_BATCH requests decode_attention runs the sm_80 kernel (bit-identical to calling it)."""
    q, k, v, cu, sl, bt = random_paged_case(28, 4, [1] * 4, [100, 900, 3000, 33], scale=3.0)
    st = make_static(k, v)
    kq, vq = to_int8(k, v, st)
    out = ck.decode_attention(q, kq, vq, torch.empty_like(q), cu, sl, bt, 128 ** -0.5, st)
    assert torch.equal(out, run_sm80(q, kq, vq, cu, sl, bt, st, 128))
