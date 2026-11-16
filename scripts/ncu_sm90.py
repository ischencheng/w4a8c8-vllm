"""One call per implementation for Nsight Compute (scripts/ext_sm90_ncu.sh): decode at batch x ctx from
argv (default 128 x 32768), sm_80 kernel, Hopper kernel cfgs from $CFGS, FlashAttention-3 FP8."""
import os
import sys

import torch
from bench_sm90 import HKV, HQ, SCALE, case, static_for
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

from kvq import cuda_kernels as ck
from kvq import quant

batch, ctx = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (128, 32768)
min_ch = int(sys.argv[3]) if len(sys.argv) > 3 else 8
q, k, v, cu, sl, bt = case(batch, ctx, 1)
st = static_for(k, v)
kq = quant.quantize(k.float() - st["k_mu"], st["k_scale"])
vq = quant.quantize(v, st["v_scale"])
out = torch.empty_like(q)
T = q.shape[0]
sg = ((torch.empty(T, HQ, 16, 128, device="cuda"), torch.empty(T, HQ, 16, device="cuda"),
       torch.empty(T, HQ, 16, device="cuda")) if batch <= 32 else (None, None, None))
kf8, vf8 = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
ones = torch.ones(batch, HKV, device="cuda")
fns = [lambda: ck.ext().int8_decode_attention(q, kq, vq, out, cu, sl, bt, st["k_scale"], st["v_scale"], SCALE, *sg,
                                              1, ck.SHORT_Q)]
for c in [int(x) for x in os.environ.get("CFGS", "0,3,10,20,1,2").split(",")]:
    fns.append(lambda c=c: ck.ext_sm90().int8_decode_attention(q, kq, vq, out, cu, sl, bt, st["k_scale"],
                                                               st["v_scale"], SCALE, *sg, 1, ck.SHORT_Q, c, min_ch))
fns.append(lambda: flash_attn_varlen_func(q=q.to(torch.float8_e4m3fn), k=kf8, v=vf8, out=out, cu_seqlens_q=cu,
                                          max_seqlen_q=1, seqused_k=sl, max_seqlen_k=ctx, softmax_scale=SCALE,
                                          causal=True, block_table=bt, fa_version=3, q_descale=ones,
                                          k_descale=ones, v_descale=ones))
for fn in fns:
    fn()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for fn in fns:
    fn()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
print("kv bytes int8", batch * ctx * HKV * 128 * 2)
