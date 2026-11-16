"""One prefill attention call per implementation, for Nsight Compute (scripts/ncu_prefill.sh).

Qwen2.5-7B shapes, one 8192-token prompt (compute-bound): the prefill kernel (i8 and f16 QK) and
FlashAttention-2 on a bf16 cache.
"""
import sys

import torch
from bench_prefill import make_case

from kvq import cuda_kernels as ck

q_len = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
c = make_case(q_len, q_len, 1)
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func, get_flash_attn_version

scale = 128 ** -0.5
out = torch.empty_like(c["q"])
plan = ck.plan_long(c["cu"].cpu(), c["sl"].cpu(), 16)
fns = [
    lambda: flash_attn_varlen_func(q=c["q"], k=c["k"], v=c["v"], out=out, cu_seqlens_q=c["cu"], max_seqlen_q=q_len,
                                   seqused_k=c["sl"], max_seqlen_k=q_len, softmax_scale=scale, causal=True,
                                   block_table=c["bt"], fa_version=get_flash_attn_version()),
    lambda: ck.prefill_attention(c["q"], c["kc"], c["vc"], out, c["cu"], c["sl"], c["bt"], plan, scale, c["st"],
                                 qk="i8", nw=8, mt=2),
    lambda: ck.prefill_attention(c["q"], c["kc"], c["vc"], out, c["cu"], c["sl"], c["bt"], plan, scale, c["st"],
                                 qk="f16", nw=8, mt=2),
]
for fn in fns:  # compile / warm up outside the profiled range
    fn()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for fn in fns:
    fn()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
