"""Is a Linear layer's output for one row independent of how many other rows share the call (batch invariance)?

    python3 scripts/batch_invariance.py --model <ckpt> --label <arm> [--llm '{...}'] [--env K=V ...]

Loads the model in-process (eager), takes the four Linear layers of decoder layer 0 and of the middle layer
(qkv_proj, o_proj, gate_up_proj, down_proj), and feeds each one the same random BF16 input rows with M = 1, 2, 8, 16,
33, 64, 128, 256, 1024, 4096 rows per call. Each call's rows are compared with the same rows of the M = 4096 call:
fraction of bit-identical output elements and the largest relative difference. It also records the kernels each call
launches (torch profiler), so a change of path with M shows up by name.

Why: in 44-v033-pdw4 the greedy outputs of W4A8 Qwen3-8B diverged early between PD consumer and colocated (common
prefix ~12% of the text, BF16 weights 93%). An INT4 x INT8 GEMM with int32 accumulation and per-token activation
scales should not depend on the other rows; a split-K with float partial sums, a per-tensor scale or a different input
path for some M would. BF16 weights are the control (cuBLAS picks different tiles by M).
Writes $OUT/batch_invariance_<label>.json.
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--llm", default="{}")
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM

    kwargs = dict(max_model_len=4096, gpu_memory_utilization=0.6, enforce_eager=True, seed=0)
    kwargs.update(json.loads(a.llm))
    llm = LLM(a.model, **kwargs)
    ms = [1, 2, 8, 16, 33, 64, 128, 256, 1024, 4096]

    def check(model):
        import torch

        layers = model.model.layers
        out = {}
        for li in (0, len(layers) // 2):
            lay = layers[li]
            mods = {"qkv_proj": lay.self_attn.qkv_proj, "o_proj": lay.self_attn.o_proj,
                    "gate_up_proj": lay.mlp.gate_up_proj, "down_proj": lay.mlp.down_proj}
            for name, mod in mods.items():
                k = mod.input_size_per_partition
                g = torch.Generator(device="cuda").manual_seed(1234 + li)
                x = torch.randn(max(ms), k, device="cuda", dtype=torch.bfloat16, generator=g)
                with torch.no_grad():
                    ref = mod(x)[0].float()
                    rows = {}
                    for m in ms:
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                            y = mod(x[:m])[0].float()
                            torch.cuda.synchronize()
                        kern = sorted({e.key[:80] for e in prof.key_averages() if e.device_type.name == "CUDA"})
                        r = ref[:m]
                        same = (y == r).float().mean().item()
                        rel = ((y - r).abs().max() / r.abs().max().clamp_min(1e-12)).item()
                        rows[m] = {"identical": round(same, 6), "max_rel_diff": rel, "kernels": kern}
                out[f"layer{li}.{name}"] = {"scheme": type(getattr(mod, "scheme", None)).__name__,
                                            "quant_method": type(mod.quant_method).__name__, "k": k, "by_m": rows}
        return out

    res = {"label": a.label, "model": a.model, "llm": json.loads(a.llm), "env": a.env,
           "layers": llm.apply_model(check)[0]}
    with open(f"{os.environ.get('OUT', '.')}/batch_invariance_{a.label}.json", "w") as f:
        json.dump(res, f, indent=1)
    for name, r in res["layers"].items():
        print(f"[bi] {a.label} {name} {r['scheme'] or r['quant_method']}: "
              + " ".join(f"M{m}={v['identical']:.3f}" for m, v in r["by_m"].items()), flush=True)


if __name__ == "__main__":
    main()
