"""H100 microbenchmark of the Hopper kernel (kvq/cuda/int8_sm90.cu) against the sm_80 kernel and
FlashAttention-3 with an FP8 cache, Qwen2.5-7B shapes (28 q heads, 4 kv heads, D 128, block 16).

Decode: batch 1 / 32 / 128 x context 1k / 4k / 32k. Verification batches: q_len 4 and 8 (G x q_len =
28 / 56 rows per kv head). Split-KV scratch as the backend passes it: 16 segments when batch <= 32
(vLLM's Triton metadata), none above; the "s64" columns give the Hopper kernel 64 segments.
Columns (us): sm80 = the existing kernel; sm90_c<cfg>[_m<min_ch>] = the Hopper kernel variants.
"""
import argparse
import json
import os

import torch
import triton
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

from kvq import cuda_kernels as ck
from kvq import quant

HQ, HKV, D, BS = 28, 4, 128, 16
SCALE = D ** -0.5
THRESH_3D = 128 // HKV


def case(batch, ctx, q_len, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages = (ctx + BS - 1) // BS
    nb = batch * pages + 1
    bt = (torch.randperm(nb - 1, generator=g, device="cuda")[: batch * pages] + 1).to(torch.int32).view(batch, pages)
    T = batch * q_len
    q = torch.randn(T, HQ, D, generator=g, device="cuda").to(torch.bfloat16)
    k = torch.randn(nb, BS, HKV, D, generator=g, device="cuda").to(torch.bfloat16)
    v = torch.randn(nb, BS, HKV, D, generator=g, device="cuda").to(torch.bfloat16)
    cu = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * q_len
    sl = torch.full((batch,), ctx, dtype=torch.int32, device="cuda")
    return q, k, v, cu, sl, bt


def static_for(k, v):
    kf = k.flatten(0, 1).float()
    mu = kf.mean(0)
    return {"k_scale": quant.scale_from_absmax((kf - mu).abs().amax(0)).contiguous(),
            "v_scale": quant.scale_from_absmax(v.flatten(0, 1).float().abs().amax(0)).contiguous(),
            "k_mu": mu.contiguous()}


GRAPH = os.environ.get("BENCH_GRAPH", "1") == "1"


def bench(fn):
    """us per call. With BENCH_GRAPH=1 (default) the call is captured in a CUDA graph and the replay is
    timed, as vLLM runs decode: host launch overhead (two cudaFuncSetAttribute + tensor-map lookup for
    the Hopper kernel, FA3's scheduler kernel) does not count."""
    fn()
    torch.cuda.synchronize()
    if not GRAPH:
        return triton.testing.do_bench(fn, warmup=25, rep=100) * 1e3
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return triton.testing.do_bench(g.replay, warmup=25, rep=100) * 1e3


QG = os.environ.get("KVQ_BENCH_QG") == "1"


def row(batch, ctx, q_len, cfgs, min_chs):
    q, k, v, cu, sl, bt = case(batch, ctx, q_len)
    st = static_for(k, v)
    kq = quant.quantize(k.float() - st["k_mu"], st["k_scale"])
    vq = quant.quantize(v, st["v_scale"])
    out = torch.empty_like(q)
    T = q.shape[0]

    def segm(S):
        if batch > THRESH_3D:
            return (None, None, None)
        return (torch.empty(T, HQ, S, D, device="cuda"), torch.empty(T, HQ, S, device="cuda"),
                torch.empty(T, HQ, S, device="cuda"))

    s16, s64 = segm(16), segm(64)
    fns = {
        "sm80": lambda: ck.ext().int8_decode_attention(q, kq, vq, out, cu, sl, bt, st["k_scale"], st["v_scale"],
                                                       SCALE, *s16, q_len, ck.SHORT_Q),
    }
    if QG:  # KVQ_BENCH_QG=1: also one q scale per 32 channels (q_group=32), suffix _g32
        fns["sm80_g32"] = lambda: ck.ext().int8_decode_attention(
            q, kq, vq, out, cu, sl, bt, st["k_scale"], st["v_scale"], SCALE, *s16, q_len, ck.SHORT_Q, q_group=32)
    for c in cfgs:
        for m in min_chs:
            fns[f"sm90_c{c}_m{m}"] = (lambda c=c, m=m: ck.ext_sm90().int8_decode_attention(
                q, kq, vq, out, cu, sl, bt, st["k_scale"], st["v_scale"], SCALE, *s16, q_len, ck.SHORT_Q, c, m))
            if QG and c % 10 != 2:   # no q groups on the wgmma variant
                fns[f"sm90_c{c}_m{m}_g32"] = (lambda c=c, m=m: ck.ext_sm90().int8_decode_attention(
                    q, kq, vq, out, cu, sl, bt, st["k_scale"], st["v_scale"], SCALE, *s16, q_len, ck.SHORT_Q, c, m,
                    q_group=32))
        if batch <= THRESH_3D:
            m = min_chs[0]
            fns[f"sm90_c{c}_m{m}_s64"] = (lambda c=c, m=m: ck.ext_sm90().int8_decode_attention(
                q, kq, vq, out, cu, sl, bt, st["k_scale"], st["v_scale"], SCALE, *s64, q_len, ck.SHORT_Q, c, m))
    kf8, vf8 = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
    ones = torch.ones(batch, HKV, device="cuda")
    common = dict(cu_seqlens_q=cu, max_seqlen_q=q_len, seqused_k=sl, max_seqlen_k=ctx, softmax_scale=SCALE,
                  causal=True, block_table=bt)
    fns["fa3_fp8"] = lambda: flash_attn_varlen_func(q=q.to(torch.float8_e4m3fn), k=kf8, v=vf8, out=out, fa_version=3,
                                                    q_descale=ones, k_descale=ones, v_descale=ones, **common)
    fns["fa3_bf16"] = lambda: flash_attn_varlen_func(q=q, k=k, v=v, out=out, fa_version=3, **common)
    r = {"batch": batch, "ctx": ctx, "q_len": q_len}
    for name, fn in fns.items():
        try:
            r[name] = bench(fn)
        except Exception as e:  # noqa: BLE001
            r[name] = None
            r[f"{name}_error"] = repr(e)[:300]
    r["kv_bytes_int8"] = batch * ctx * HKV * D * 2
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfgs", default="0,1,2")
    ap.add_argument("--min-ch", default="8")
    ap.add_argument("--quick", action="store_true", help="only the three batch x 32k decode points")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfgs = [int(x) for x in args.cfgs.split(",")]
    min_chs = [int(x) for x in args.min_ch.split(",")]
    pts = [(b, c, 1) for b in (1, 32, 128) for c in (1024, 4096, 32768)]
    if os.environ.get("SMALL_BATCH"):
        pts = [(b, c, 1) for b in (1, 2, 4, 8, 16) for c in (1024, 4096, 32768)]
    if os.environ.get("SMALL_BATCH"):
        pass
    elif args.quick:
        pts = [(b, 32768, 1) for b in (1, 32, 128)] + [(32, 1024, 1)]
    else:
        pts += [(b, c, ql) for ql in (4, 8) for b in (1, 32) for c in (4096, 32768)]
    rows = []
    for b, c, ql in pts:
        rows.append(row(b, c, ql, cfgs, min_chs))
        r = rows[-1]
        print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()
                          if not k.endswith("_error")}), flush=True)
        for k, v in r.items():
            if k.endswith("_error"):
                print("  ", k, v, flush=True)
    with open(f"{os.environ['OUT']}/bench_sm90{args.tag}.json", "w") as f:
        json.dump({"gpu": torch.cuda.get_device_name(), "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
