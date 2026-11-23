"""Kernel-level prefill attention time: the prefill kernel on the INT8 cache vs the earlier long path
(dequantize the pages + FlashAttention) vs FlashAttention-2 on a bf16 cache (what vLLM runs for bf16).

Qwen2.5-7B attention shapes (28 q heads, 4 kv heads, head_dim 128), block size 16, pages scattered.
A point "q:L[xB]" is B requests of q query tokens behind L - q cached tokens (q == L: a plain prefill).
Writes $OUT/bench_prefill.json: median ms per method and the effective TFLOPS (causal FLOPs
4 * D * sum over query rows of the keys each row sees, per q head).
"""
import argparse
import json
import os
import statistics

import torch

from kvq import cuda_kernels as ck
from kvq import quant


def make_case(q_len, L, B, hq=28, hkv=4, d=128, bs=16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages = -(-L // bs)
    nb = B * pages + 16
    perm = torch.randperm(nb, generator=g, device="cuda").to(torch.int32)
    bt = perm[:B * pages].reshape(B, pages).contiguous()
    k = torch.randn(nb, bs, hkv, d, generator=g, device="cuda").to(torch.bfloat16)
    v = torch.randn(nb, bs, hkv, d, generator=g, device="cuda").to(torch.bfloat16)
    q = torch.randn(B * q_len, hq, d, generator=g, device="cuda").to(torch.bfloat16)
    cu = torch.arange(0, B * q_len + 1, q_len, dtype=torch.int32, device="cuda")
    sl = torch.full((B,), L, dtype=torch.int32, device="cuda")
    mu = k.float().mean((0, 1))
    st = {"k_scale": quant.scale_from_absmax((k.float() - mu).abs().amax((0, 1))).contiguous(),
          "v_scale": quant.scale_from_absmax(v.float().abs().amax((0, 1))).contiguous(), "k_mu": mu.contiguous()}
    kv = torch.zeros(nb, hkv, bs, 2 * d, dtype=torch.int8, device="cuda")  # vLLM's logical int8 layout
    kc, vc = kv.transpose(1, 2).split(d, dim=-1)
    kc.copy_(quant.quantize(k.float() - mu, st["k_scale"]))
    vc.copy_(quant.quantize(v.float(), st["v_scale"]))
    return dict(q=q, k=k, v=v, kc=kc, vc=vc, cu=cu, sl=sl, bt=bt, st=st, q_len=q_len, L=L, B=B)


def flops(c, hq=28, d=128):
    rows = torch.arange(c["q_len"], dtype=torch.float64)
    keys = (c["L"] - c["q_len"] + 1 + rows).sum().item()
    return 4 * d * hq * keys * c["B"]


def timeit(fn, reps, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default="1024:1024,2048:2048,4096:4096,8192:8192,16384:16384,32768:32768,"
                                         "8192:16384,2048:2048x8")
    ap.add_argument("--methods", default="i8_nw4_mt1,i8_nw4_mt2,i8_nw8_mt2,f16_nw4_mt2,dequant_fa2,fa2_bf16")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func, get_flash_attn_version

    fa_ver = get_flash_attn_version()
    scale = 128 ** -0.5
    rows = []
    for pt in args.points.split(","):
        ql, rest = pt.split(":")
        L, B = (rest.split("x") + ["1"])[:2]
        c = make_case(int(ql), int(L), int(B))
        reps = 20 if c["L"] * c["B"] <= 16384 else 7
        F = flops(c)
        out = torch.empty_like(c["q"])
        res = {"q_len": c["q_len"], "L": c["L"], "B": c["B"], "tflop": F / 1e12}
        outs = {}
        for m in args.methods.split(","):
            if m == "fa2_bf16":
                fn = lambda: flash_attn_varlen_func(
                    q=c["q"], k=c["k"], v=c["v"], out=out, cu_seqlens_q=c["cu"], max_seqlen_q=c["q_len"],
                    seqused_k=c["sl"], max_seqlen_k=c["L"], softmax_scale=scale, causal=True, block_table=c["bt"],
                    fa_version=fa_ver)
            elif m == "dequant_fa2":
                saved, ck.LONG_PATH = ck.LONG_PATH, "fa2"
                plan = ck.plan_long(c["cu"].cpu(), c["sl"].cpu(), 16)
                ck.LONG_PATH = saved
                fn = lambda plan=plan: ck.long_attention(c["q"], c["kc"], c["vc"], out, c["cu"], c["sl"], c["bt"],
                                                         c["q_len"], plan, scale, c["st"])
            else:
                # i8_nw4_mt2: this kernel; i8g_...: with one q scale per 32 channels (q_group=32);
                # alt0-i8_nw4_mt2: the first file of KVQ_PREFILL_ALT_SRC, ...
                alt = int(m[3:m.index("-")]) if m.startswith("alt") else -1
                qk, nw, mt = m.split("-")[-1].split("_")
                qg = 32 if qk == "i8g" else 0
                qk = "i8" if qk == "i8g" else qk
                plan = ck.plan_long(c["cu"].cpu(), c["sl"].cpu(), 16)
                fn = lambda plan=plan, qk=qk, nw=int(nw[2:]), mt=int(mt[2:]), alt=alt, qg=qg: ck.prefill_attention(
                    c["q"], c["kc"], c["vc"], out, c["cu"], c["sl"], c["bt"], plan, scale, c["st"], qk=qk, nw=nw,
                    mt=mt, alt=alt, q_group=qg)
            ms = timeit(fn, reps)
            fn()
            outs[m] = out.clone()
            res[m] = {"ms": ms, "tflops": F / ms / 1e9}
        if "fa2_bf16" in outs:
            ref = outs["fa2_bf16"].float()
            for m, o in outs.items():
                res[m]["rel_l2_vs_fa2_bf16"] = ((o.float() - ref).norm() / ref.norm()).item()
        print(json.dumps(res), flush=True)
        rows.append(res)
        del c
        torch.cuda.empty_cache()
    out_dir = os.environ.get("OUT", ".")
    with open(os.path.join(out_dir, f"bench_prefill{'_' + args.label if args.label else ''}.json"), "w") as f:
        json.dump({"gpu": torch.cuda.get_device_name(), "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
