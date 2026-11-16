"""One INT8 attention call per shape inside a profiler range, for Nsight Compute.

    ncu --profile-from-start off -k regex:int8_decode ... python3 scripts/bench_tune_ncu.py

KVQ_NCU_SHAPES="1x32768x1,128x32768x1,32x4096x5" (batch x ctx x q_len; default: the 9 decode shapes
batch {1, 32, 128} x ctx {1k, 4k, 32k} plus q_len 5 at batch 1/32 x 4k). Qwen2.5-7B shapes, the
backend's split-KV rule, the INT8 cache in vLLM's page layout. KVQ_CUDA_SRC selects another kernel version, as in cuda_kernels.ext().
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_kernels import D, HQ, SCALE, THRESH_3D, static_for  # noqa: E402
from bench_short_q import case  # noqa: E402

from kvq import cuda_kernels as ck  # noqa: E402
from kvq import quant  # noqa: E402



def vllm_layout(kq, vq):
    """The INT8 cache as the backend sees it: vLLM's [blocks, kv heads, block, 2 D] pages split into K | V
    views [blocks, block, kv heads, D] (a page of one head is 4 KB contiguous, K and V rows interleaved)."""
    nb, bs, h, d = kq.shape
    kv = torch.empty(nb, h, bs, 2 * d, dtype=torch.int8, device=kq.device)
    kc, vc = kv.transpose(1, 2).split(d, dim=-1)
    kc.copy_(kq)
    vc.copy_(vq)
    return kc, vc


if __name__ != "__main__":
    shapes = []
else:
    spec = os.environ.get("KVQ_NCU_SHAPES")
    if spec:
        shapes = [tuple(int(x) for x in s.split("x")) for s in spec.split(",")]
    else:
        shapes = [(b, c, 1) for b in (1, 32, 128) for c in (1024, 4096, 32768)] + [(1, 4096, 5), (32, 4096, 5)]
for batch, ctx, q_len in shapes:
    q, k, v, cu, sl, bt = case(batch, ctx, q_len)
    st = static_for(k, v)
    kq, vq = vllm_layout(quant.quantize(k.float() - st["k_mu"], st["k_scale"]), quant.quantize(v, st["v_scale"]))
    del k, v
    segm = None
    if batch <= THRESH_3D and q.shape[0] <= THRESH_3D:
        segm = (torch.empty(THRESH_3D, HQ, 16, D, device="cuda"), torch.empty(THRESH_3D, HQ, 16, device="cuda"),
                torch.empty(THRESH_3D, HQ, 16, device="cuda"))
    out = torch.empty_like(q)
    ck.decode_attention(q, kq, vq, out, cu, sl, bt, SCALE, st, segm=segm, max_query_len=q_len)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    ck.decode_attention(q, kq, vq, out, cu, sl, bt, SCALE, st, segm=segm, max_query_len=q_len)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    print(f"profiled batch {batch} ctx {ctx} q_len {q_len} split {segm is not None} "
          f"kv_bytes {batch * ctx * 4 * 128 * 2}", flush=True)
    del q, kq, vq, out
    torch.cuda.empty_cache()
