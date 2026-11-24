"""Per-step time breakdown of the traces written by scripts/profile_moe.py.

    python3 scripts/profile_moe_analyze.py results/<run> [--json out.json] [--top 20]

For each arm and window (prefill / decode): engine steps, GPU busy time per step (union of kernel intervals), kernel
time per step by category, and the top kernels by name with their grid sizes, so that categories can be checked
against the real kernel names (the first run prints them; the regexes below were written before seeing Humming's).
Categories are matched in order; a Humming or Marlin kernel that is not matched as MoE counts as a dense GEMM.
Humming's kernel names carry no "moe" but do carry the GEMM shape, `Shape<0u, N, K>`: --moe-shapes lists the expert
GEMMs' N x K (Qwen3-30B-A3B: gate_up 1536 x 2048, down 2048 x 768) and those count as MoE GEMMs. The MoE combine
(`moe_fused_mul_sum_kernel`, `moe_sum`) counts as routing. Collectives (NCCL, vLLM's custom all-reduce) come first, as comm.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_native_analyze import load, union  # noqa: E402

CATS = [
    ("comm", re.compile(r"nccl|all_?reduce|reduce_?scatter|all_?gather|cross_device|one_?shot|two_?shot|custom_ar|"
                        r"multimem|symm", re.I)),
    ("moe_gemm", re.compile(r"fused_moe|marlin_moe|moe_wna16|MoeGemm|grouped_gemm|humming.*(moe|indexed|expert)",
                            re.I)),
    ("moe_route", re.compile(r"topk|moe_align|align_block|moe_sum|moe_fused_mul_sum|permute|count_and_sort|expert|"
                             r"gating|router", re.I)),
    ("act_quant", re.compile(r"quant|per_token|scaled_int8|process_input", re.I)),
    ("attention", re.compile(r"flash|unified_attention|attn|split_reduce|reduce_segments|softmax|kvq", re.I)),
    ("kv_write", re.compile(r"reshape_and_cache|quant_cache|cache_kernel", re.I)),
    ("dense_gemm", re.compile(r"gemm|cutlass|xmma|s16816|sm80_|Kernel2|cublas|nvjet|humming|marlin", re.I)),
    ("norm_act", re.compile(r"rms|norm|silu|act_and_mul|rotary", re.I)),
    ("sampling", re.compile(r"sort|argmax|sample|multinomial|cumsum", re.I)),
]


MOE_SHAPES = {(1536, 2048), (2048, 768)}
HUMMING_SHAPE = re.compile(r"humming<[^,]*, Shape<0u, (\d+)u, (\d+)u>")


def cat(name):
    m = HUMMING_SHAPE.search(name)
    if m and (int(m.group(1)), int(m.group(2))) in MOE_SHAPES:
        return "moe_gemm"
    for c, rx in CATS:
        if rx.search(name):
            return c
    return "other"


def analyze(path, top):
    ev = load(path)
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    steps = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "user_annotation"
             and str(e.get("name", "")).startswith("execute_context")]
    kernels = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not kernels:
        return {"trace": os.path.basename(path), "error": "no GPU events"}
    n = max(len(steps), 1)
    by_cat, by_name, grids = collections.Counter(), collections.Counter(), {}
    for e in kernels:
        by_cat[cat(e["name"])] += e["dur"]
        key = e["name"][:110]
        by_name[key] += e["dur"]
        grids.setdefault(key, collections.Counter())[str(e.get("args", {}).get("grid"))] += 1
    busy = union([(e["ts"], e["ts"] + e["dur"]) for e in kernels])
    k0 = min(e["ts"] for e in kernels)
    k1 = max(e["ts"] + e["dur"] for e in kernels)
    return {
        "trace": os.path.basename(path), "steps": len(steps),
        "step_names": collections.Counter(re.sub(r"\d+", "#", s["name"]) for s in steps).most_common(3),
        "gpu_window_ms_per_step": (k1 - k0) / n / 1e3,
        "gpu_busy_ms_per_step": busy / n / 1e3,
        "gpu_busy_ms_total": busy / 1e3,
        "kernel_sum_ms_per_step": sum(e["dur"] for e in kernels) / n / 1e3,
        "kernels_per_step": len(kernels) / n,
        "by_category_ms_per_step": {c: round(v / n / 1e3, 4) for c, v in by_cat.most_common()},
        "by_category_ms_total": {c: round(v / 1e3, 2) for c, v in by_cat.most_common()},
        "top_kernels_ms_per_step": [(k, round(v / n / 1e3, 4), cat(k), grids[k].most_common(2))
                                    for k, v in by_name.most_common(top)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--json")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--moe-shapes", default="1536x2048,2048x768", help="N x K of the expert GEMMs (Humming names)")
    a = ap.parse_args()
    MOE_SHAPES.clear()
    MOE_SHAPES.update(tuple(int(x) for x in s.split("x")) for s in a.moe_shapes.split(","))
    out = {}
    for d in sorted(glob.glob(os.path.join(a.run_dir, "trace_*"))):
        arm = os.path.basename(d)[len("trace_"):]
        out[arm] = {}
        for window in ("prefill", "decode"):
            files = sorted(f for f in glob.glob(os.path.join(d, "**", "*.json*"), recursive=True)
                           if os.path.basename(f).startswith(window))
            rows = [analyze(f, a.top) for f in files]
            out[arm][window] = rows
            for r in rows:
                print(f"== {arm} / {window}: {r.get('trace')}")
                print(json.dumps({k: v for k, v in r.items() if k != "trace"}, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
