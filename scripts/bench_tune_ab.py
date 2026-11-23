"""Interleaved A/B of INT8 attention kernel versions for decode (q_len 1) and verification (q_len 5),
Qwen2.5-7B shapes (28 q heads, 4 kv heads, D 128, block 16), batch {1, 32, 128} x ctx {1k, 4k, 32k}.

  KVQ_AB="base=scripts/_prev_kernel/base.cu,noswz=kvq/cuda/int8_kv.cu:-DKVQ_SWIZZLE=0"   versions to
                                       compare, each built as its own extension (path[:-Dflag...]);
                                       "cur" = kvq/cuda/int8_kv.cu as cuda_kernels builds it
  KVQ_AB_ROUNDS=5                       rounds; inside a round every version runs once, order rotated
  KVQ_AB_SHAPES="1x1024,128x32768"      subset of batch x ctx (default: all 9)
  KVQ_AB_QLENS="1,5"
  KVQ_AB_G32=1                          also time "cur" with one q scale per 32 channels (q_group=32), as "cur_g32"

Every version is checked against the first one on the same inputs (max |diff| of the output) before
timing. KVQ_AB_GRAPH=1 (default) times CUDA-graph replays of 20 calls, i.e. GPU time without host launches. Prints one JSON line per (shape, q_len) with the median and min over rounds (us) and FA2 bf16.
"""
import json
import os
import statistics

import torch
from bench_kernels import D, HQ, SCALE, THRESH_3D, bench, static_for
from bench_short_q import case
from bench_tune_ncu import vllm_layout
from torch.utils.cpp_extension import load
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

from kvq import cuda_kernels as ck
from kvq import quant

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ck.ext()  # sets TORCH_CUDA_ARCH_LIST for this GPU
versions = {"cur": ck.ext()}
for item in filter(None, os.environ.get("KVQ_AB", "").split(",")):
    name, spec = item.split("=", 1)
    path, *defs = spec.split(":")   # "kvq/cuda/int8_kv.cu:-DKVQ_SWIZZLE=0" builds a variant of a source
    versions[name] = load(name=f"kvq_ab_{name}", sources=[os.path.join(ROOT, path)],
                          extra_cuda_cflags=["-O3", "-lineinfo", *defs], verbose=False)
G32 = os.environ.get("KVQ_AB_G32") == "1"
order = [n for n in versions if n != "cur"] + ["cur"] + (["cur_g32"] if G32 else [])
ROUNDS = int(os.environ.get("KVQ_AB_ROUNDS", 5))
shapes = [(b, c) for b in (1, 32, 128) for c in (1024, 4096, 32768)]
if os.environ.get("KVQ_AB_SHAPES"):
    shapes = [tuple(int(x) for x in s.split("x")) for s in os.environ["KVQ_AB_SHAPES"].split(",")]
qlens = [int(x) for x in os.environ.get("KVQ_AB_QLENS", "1,5").split(",")]

GRAPH = int(os.environ.get("KVQ_AB_GRAPH", 1))
REPS = 20


def graphed(fn):
    """KVQ_AB_GRAPH=1 (default): REPS calls captured in one CUDA graph, timed by replay (decode runs in full
    graphs in vLLM, so host launch overhead is not part of the comparison); returns (callable, calls)."""
    if not GRAPH:
        return fn, 1
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(REPS):
            fn()
    return g.replay, REPS


for batch, ctx in shapes:
    for q_len in qlens:
        q, k, v, cu, sl, bt = case(batch, ctx, q_len)
        st = static_for(k, v)
        kq, vq = vllm_layout(quant.quantize(k.float() - st["k_mu"], st["k_scale"]), quant.quantize(v, st["v_scale"]))
        n = q.shape[0]
        segm = None
        if batch <= THRESH_3D and n <= THRESH_3D:  # the backend's split-KV rule
            segm = (torch.empty(THRESH_3D, HQ, 16, D, device="cuda"), torch.empty(THRESH_3D, HQ, 16, device="cuda"),
                    torch.empty(THRESH_3D, HQ, 16, device="cuda"))
        so, sm, ss = segm if segm else (None, None, None)
        outs = {name: torch.empty_like(q) for name in versions}
        calls = {name: (lambda e=e, o=outs[name]: e.int8_decode_attention(
            q, kq, vq, o, cu, sl, bt, st["k_scale"], st["v_scale"], SCALE, so, sm, ss, q_len, ck.SHORT_Q))
            for name, e in versions.items()}
        if G32:
            outs["cur_g32"] = torch.empty_like(q)
            calls["cur_g32"] = lambda o=outs["cur_g32"]: versions["cur"].int8_decode_attention(
                q, kq, vq, o, cu, sl, bt, st["k_scale"], st["v_scale"], SCALE, so, sm, ss, q_len, ck.SHORT_Q,
                q_group=32)
        for name in order:
            calls[name]()
        torch.cuda.synchronize()
        diff = {name: (outs[name].float() - outs[order[0]].float()).abs().max().item() for name in order[1:]}
        timed = {name: graphed(calls[name]) for name in order}
        times = {name: [] for name in order}
        for r in range(ROUNDS):
            for name in order[r % len(order):] + order[:r % len(order)]:
                fn, reps = timed[name]
                times[name].append(bench(fn) / reps)
        fo = torch.empty_like(q)
        fn, reps = graphed(lambda: flash_attn_varlen_func(
            q=q, k=k, v=v, out=fo, cu_seqlens_q=cu, max_seqlen_q=q_len, seqused_k=sl, max_seqlen_k=ctx,
            softmax_scale=SCALE, causal=True, block_table=bt, fa_version=2))
        fa2 = bench(fn) / reps
        del timed
        row = {"batch": batch, "ctx": ctx, "q_len": q_len, "split": segm is not None, "fa2": round(fa2, 1)}
        for name in order:
            row[name] = round(statistics.median(times[name]), 1)
            row[name + "_min"] = round(min(times[name]), 1)
        row["maxdiff"] = {k_: round(v_, 4) for k_, v_ in diff.items()}
        print(json.dumps(row), flush=True)
        del q, k, v, kq, vq, outs, fo
        torch.cuda.empty_cache()
