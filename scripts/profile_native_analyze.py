"""Per-step summary of the decode traces written by scripts/profile_native.py.

For each arm: engine steps in the window (vLLM's execute_context_* annotations), step period
(start to start), GPU busy time per step (union of kernel intervals), kernel time per step by
category, kernel launches per step, and the host launch APIs seen (graph replays vs single
kernel launches). Usage: profile_native_analyze.py results/31-profile-native [--json out.json]
"""
import argparse
import collections
import glob
import gzip
import json
import os
import re

CATS = [
    ("attention", re.compile(r"flash|unified_attention|attn|split_reduce|reduce_segments|softmax", re.I)),
    ("kv_write", re.compile(r"reshape_and_cache|quant_cache|cache_kernel", re.I)),
    ("gemm", re.compile(r"gemm|cutlass|xmma|s16816|sm80_|sm90_|Kernel2|cublas|nvjet", re.I)),
    ("norm_act", re.compile(r"rms|norm|silu|act_and_mul|rotary", re.I)),
    ("sampling", re.compile(r"sort|topk|argmax|sample|multinomial|cumsum", re.I)),
]


def cat(name):
    for c, rx in CATS:
        if rx.search(name):
            return c
    return "other"


def union(iv):
    iv.sort()
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)


def analyze(path):
    ev = load(path)
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    # The step annotation appears twice (CPU user_annotation and its GPU mirror); count the CPU one.
    steps = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "user_annotation"
             and str(e.get("name", "")).startswith("execute_context")]
    steps.sort(key=lambda e: e["ts"])
    kernels = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    api = collections.Counter(e["name"] for e in ev
                              if e.get("ph") == "X" and e.get("cat") in ("cuda_runtime", "cuda_driver"))
    if not kernels:
        return {"trace": path, "error": "no GPU events"}
    k0 = min(e["ts"] for e in kernels)
    k1 = max(e["ts"] + e["dur"] for e in kernels)
    n = max(len(steps), 1)
    if len(steps) >= 2:
        period = (steps[-1]["ts"] - steps[0]["ts"]) / (len(steps) - 1)
    else:
        period = (k1 - k0) / n
    by_cat, by_name = collections.Counter(), collections.Counter()
    for e in kernels:
        by_cat[cat(e["name"])] += e["dur"]
        by_name[e["name"][:90]] += e["dur"]
    busy = union([(e["ts"], e["ts"] + e["dur"]) for e in kernels])
    return {
        "trace": os.path.basename(path), "steps": len(steps),
        "step_names": collections.Counter(re.sub(r"\d+", "#", s["name"]) for s in steps).most_common(3),
        "step_period_ms": period / 1e3,
        "gpu_window_ms_per_step": (k1 - k0) / n / 1e3,
        "gpu_busy_ms_per_step": busy / n / 1e3,
        "kernel_sum_ms_per_step": sum(e["dur"] for e in kernels) / n / 1e3,
        "kernels_per_step": len(kernels) / n,
        "by_category_ms_per_step": {c: v / n / 1e3 for c, v in by_cat.most_common()},
        "top_kernels_ms_per_step": [(k, v / n / 1e3) for k, v in by_name.most_common(12)],
        "launch_api_per_step": {k: v / n for k, v in api.most_common(8)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--json")
    args = ap.parse_args()
    out = {}
    for d in sorted(glob.glob(os.path.join(args.run_dir, "trace_*"))):
        arm = os.path.basename(d)[len("trace_"):]
        files = [f for f in glob.glob(os.path.join(d, "**", "*.json*"), recursive=True)]
        rows = [analyze(f) for f in sorted(files)]
        rows = [r for r in rows if "error" not in r] or rows
        out[arm] = rows
        for r in rows:
            print(f"== {arm}: {r.get('trace')}")
            print(json.dumps({k: v for k, v in r.items() if k != "trace"}, indent=1))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
