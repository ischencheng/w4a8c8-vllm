"""Follow-up to profile_native.py: is vLLM's int8_per_token_head decode slow because of where the
scales live? Inside an engine built with int8_per_token_head (TRITON_ATTN), take layer 0's cache
views exactly as TritonAttentionImpl hands them to the kernel (K/V rows with each head's float32
scale packed inline) and time kernel_unified_attention on them at batch x ctx, against the same
kernel on (b) the same packing with each half padded to a 16-byte multiple and (c) separate
contiguous int8 K/V plus separate scale tensors. Same random contents in all three; outputs are
compared. Then scan Triton's cache for the kernel's PTX and count global load widths per variant.
Writes layout_<label>.json.
"""
import argparse
import glob
import json
import os
import re
import shutil

import torch


def _bench_in_worker(worker, batch, ctx, out_dir):
    import triton
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    fwd = worker.vllm_config.compilation_config.static_forward_context
    names = [n for n in fwd if getattr(fwd[n], "kv_cache", None) is not None and hasattr(fwd[n], "impl")]
    name = min(names, key=lambda n: int(re.search(r"layers\.(\d+)\.", n).group(1)))
    layer = fwd[name]
    impl, kv = layer.impl, layer.kv_cache
    k, v = impl._pth_key_value_caches(kv)
    ks, vs = impl._k_scale_cache, impl._v_scale_cache
    info = {"layer": name, "kv_cache": {"shape": list(kv.shape), "stride": list(kv.stride()), "dtype": str(kv.dtype)},
            "k_view": {"shape": list(k.shape), "stride": list(k.stride())},
            "k_scale_view": {"shape": list(ks.shape), "stride": list(ks.stride()),
                             "byte_offset_mod16": (ks.data_ptr() - kv.data_ptr()) % 16},
            "kv_quant_mode": str(impl._kv_quant_mode)}
    dev = kv.device
    nb_e, bs, hkv, padded = k.shape
    d = impl.head_size
    hq = impl.num_heads
    pages = ctx // bs
    need = batch * pages + 1
    g = torch.Generator(device=dev).manual_seed(0)
    # Random int8 K/V and positive scales; written into the engine's own cache (the engine is idle now).
    kd = torch.randint(-127, 128, (need, bs, hkv, d), generator=g, device=dev, dtype=torch.int8)
    vd = torch.randint(-127, 128, (need, bs, hkv, d), generator=g, device=dev, dtype=torch.int8)
    ksd = torch.rand(need, bs, hkv, generator=g, device=dev) * 0.02 + 0.01
    vsd = torch.rand(need, bs, hkv, generator=g, device=dev) * 0.02 + 0.01
    k[:need, ..., :d] = kd
    v[:need, ..., :d] = vd
    ks[:need] = ksd
    vs[:need] = vsd

    # (b) inline scales, each half padded to 144 bytes (row 288 bytes, a multiple of 16)
    half = 144
    buf = torch.zeros(need, bs, hkv, 2 * half, dtype=torch.int8, device=dev)
    kp, vp = buf[..., :d], buf[..., half:half + d]
    kp.copy_(kd)
    vp.copy_(vd)
    f32 = torch.tensor([], dtype=torch.float32, device=dev).set_(buf.untyped_storage())
    st = (bs * hkv * 2 * half // 4, hkv * 2 * half // 4, 2 * half // 4)
    ksp = torch.as_strided(f32, (need, bs, hkv), st, storage_offset=d // 4)
    vsp = torch.as_strided(f32, (need, bs, hkv), st, storage_offset=(half + d) // 4)
    ksp.copy_(ksd)
    vsp.copy_(vsd)
    # (c) separate contiguous tensors
    kc, vc, ksc, vsc = kd.contiguous(), vd.contiguous(), ksd.contiguous(), vsd.contiguous()

    bt = (torch.randperm(need - 1, generator=g, device=dev)[: batch * pages] + 1).to(torch.int32).view(batch, pages)
    q = (torch.randn(batch, hq, d, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    cu = torch.arange(batch + 1, dtype=torch.int32, device=dev)
    sl = torch.full((batch,), ctx, dtype=torch.int32, device=dev)
    thr, segs = 128 // hkv, 16
    seg_kw = dict(seq_threshold_3D=thr, num_par_softmax_segments=segs,
                  softmax_segm_output=torch.empty(thr, hq, segs, d, device=dev),
                  softmax_segm_max=torch.empty(thr, hq, segs, device=dev),
                  softmax_segm_expsum=torch.empty(thr, hq, segs, device=dev))

    def run(kk, vv, kss, vss, out):
        unified_attention(q, kk, vv, out, cu, 1, sl, ctx, impl.scale, True, (-1, -1), bt, 0, None, None, None,
                          **seg_kw, kv_quant_mode=impl._kv_quant_mode, k_scale_cache=kss, v_scale_cache=vss)

    variants = {"engine_packed": (k, v, ks, vs), "packed_pad16": (kp, vp, ksp, vsp),
                "separate_contiguous": (kc, vc, ksc, vsc)}
    outs, times = {}, {}
    for nm, args in variants.items():
        out = torch.empty_like(q)
        run(*args, out)
        torch.cuda.synchronize()
        times[nm] = triton.testing.do_bench(lambda: run(*args, out), warmup=25, rep=200) * 1e3
        outs[nm] = out.float()
        info.setdefault("strides", {})[nm] = {"k": list(args[0].stride()), "k_scale": list(args[2].stride())}
    ref = outs["separate_contiguous"]
    info["kernel_us"] = times
    info["max_abs_diff_vs_contiguous"] = {nm: (o - ref).abs().max().item() for nm, o in outs.items()}
    kv_bytes = batch * ctx * hkv * 2 * d  # int8 K and V the kernel must read
    info["effective_GBps"] = {nm: kv_bytes / (t * 1e3) for nm, t in times.items()}
    info["batch"], info["ctx"] = batch, ctx

    # PTX of every compiled kernel_unified_attention variant: count global load widths.
    cache = os.environ.get("TRITON_CACHE_DIR", os.path.expanduser("~/.triton/cache"))
    ptx_rows = []
    found = glob.glob(os.path.join(cache, "**", "kernel_unified_attention*.ptx"), recursive=True)
    if not found:
        found = glob.glob("/root/**/kernel_unified_attention*.ptx", recursive=True)
    info["triton_cache"] = cache
    for p in found:
        txt = open(p).read()
        loads = {w: len(re.findall(rf"ld\.global(?:\.[a-z0-9]+)*\.{w}\b", txt))
                 for w in ("v4.b32", "v2.b32", "b32", "v4.b16", "v2.b16", "b16", "b8", "u8", "s8", "v2.b8", "v4.b8")}
        meta = {}
        mj = p[:-4] + ".json"
        if os.path.exists(mj):
            m = json.load(open(mj))
            meta = {k: m.get(k) for k in ("num_warps", "num_stages") if k in m}
        int8 = "i8" in txt or "s8" in txt
        dst = os.path.join(out_dir, "ptx", os.path.basename(os.path.dirname(p)) + ".ptx")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(p, dst)
        ptx_rows.append({"file": os.path.basename(dst), "loads": {k: c for k, c in loads.items() if c},
                         "mentions_int8": int8, "lines": txt.count("\n"), **meta})
    info["ptx"] = ptx_rows
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=4096)
    args = ap.parse_args()
    from vllm import LLM

    out = os.environ["OUT"]
    llm = LLM(args.model, max_model_len=8192, gpu_memory_utilization=0.75, enable_prefix_caching=False,
              kv_cache_dtype="int8_per_token_head", attention_config={"backend": "TRITON_ATTN"})
    llm.generate(["Hello, my name is"] * 4)  # compile the decode kernels once

    def fn(worker):
        import torch

        with torch.inference_mode():  # the cache tensors are inference tensors
            return _bench_in_worker(worker, args.batch, args.ctx, out)

    info = llm.collective_rpc(fn)[0]
    print(json.dumps(info, indent=1), flush=True)
    with open(f"{out}/layout_b{args.batch}_c{args.ctx}.json", "w") as f:
        json.dump(info, f, indent=1)


if __name__ == "__main__":
    main()
