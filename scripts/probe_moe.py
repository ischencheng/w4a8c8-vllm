"""Which MoE method, expert kernel and activation format vLLM actually uses for a checkpoint, on this GPU.

    python3 scripts/probe_moe.py --model /wq/ckpt/moe_w4a16 --label w4a16_humming_int8 \
        --llm '{"moe_backend": "humming"}' --env VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8"}'

Same approach as project 5's scripts/probe_path.py (dense layers), extended to MoE. Three kinds of evidence:
  1. the first MoE layer as built: quant method, WNA16 backend, expert class, Marlin's input_dtype, Humming's
     input_quant_mode per sublayer (w13 / w2), the weight tensors' dtype and shape; and the scheme / kernel of the
     dense projections of layer 0
  2. the CUDA kernels that ran while generating 8 tokens (torch profiler, engine in-process and eager), with counts
  3. counts of the Python-level calls that quantize MoE inputs (Marlin's marlin_quant_input with its dtype,
     Humming's may_process_input), and the greedy text + prompt logprobs of a fixed text, to compare configurations
Writes $OUT/probe_<label>.json and prints one "[probe] {...}" summary line.
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

TEXT = ("The quick brown fox jumps over the lazy dog. In 1905 Albert Einstein published four "
        "papers that changed physics: on the photoelectric effect, Brownian motion, special "
        "relativity, and mass-energy equivalence. Question: what is 17 times 23? Answer: 391.")


def _shape(t):
    return [str(t.dtype), list(t.shape)]


def inspect(model):
    """Runs inside the worker (apply_model); returns plain Python values only."""
    out = {"moe": None, "dense_layer0": {}}
    for name, m in model.named_modules():
        qm = getattr(m, "quant_method", None)
        if out["moe"] is None and qm is not None and hasattr(m, "moe_config"):
            d = {"layer": name, "layer_class": type(m).__name__, "quant_method": type(qm).__name__}
            for k in ("wna16_backend", "input_dtype", "is_marlin", "group_size"):
                if hasattr(qm, k):
                    d[f"qm.{k}"] = str(getattr(qm, k))
            mk = getattr(qm, "moe_kernel", None)
            fe = getattr(mk, "fused_experts", None) if mk is not None else None
            d["moe_kernel"] = type(mk).__name__ if mk is not None else None
            d["experts"] = type(fe).__name__ if fe is not None else None
            if fe is not None and hasattr(fe, "input_dtype"):
                d["experts.input_dtype"] = str(fe.input_dtype)
            for owner, tag in ((fe, "experts"), (m, "layer"), (qm, "qm")):
                hc = getattr(owner, "humming_configs", None) if owner is not None else None
                if hc and "humming" not in d:
                    d["humming"] = {}
                    for sub, c in hc.items():
                        mode = getattr(c, "input_quant_mode", None)
                        d["humming"][sub] = {"from": tag, "input_quant_mode": str(mode),
                                             "should_quantize": bool(getattr(mode, "should_quantize", False)),
                                             "a_dtype": str(getattr(c, "a_dtype", None)),
                                             "b_dtype": str(getattr(c, "b_dtype", None))}
            ins = getattr(m, "input_schemas", None)
            if ins:
                d["layer.input_schemas"] = {k: str(v) for k, v in ins.items()}
            qc = getattr(fe, "quant_config", None) if fe is not None else None
            if qc is not None:
                d["quant_config"] = {k: str(getattr(qc, k)) for k in
                                     ("quant_dtype", "weight_quant_dtype", "per_act_token_quant", "per_out_ch_quant",
                                      "block_shape") if hasattr(qc, k)}
            d["tensors"] = {p: _shape(t) for p, t in m.named_parameters(recurse=False) if p.startswith("w13")}
            out["moe"] = d
        if ".layers.0." in name and "mlp.experts" not in name:
            scheme = getattr(m, "scheme", None)
            if scheme is None:
                continue
            kernel = getattr(scheme, "kernel", None)
            info = {"scheme": type(scheme).__name__, "kernel": type(kernel).__name__ if kernel is not None else None}
            lc = getattr(kernel, "layer_config", None)
            if lc is not None:
                mode = getattr(lc, "input_quant_mode", None)
                info["humming_input_quant"] = str(mode)
            out["dense_layer0"][name] = info
    return out


def ep_view(model):
    """The EP view of the first MoE layer, for ep_smoke.py; runs inside the worker (apply_model), plain values only."""
    for name, m in model.named_modules():
        if getattr(m, "quant_method", None) is not None and hasattr(m, "moe_config"):
            pc = m.moe_config.moe_parallel_config
            d = {"layer": name, "use_ep": bool(pc.use_ep), "ep_rank": pc.ep_rank, "ep_size": pc.ep_size,
                 "tp_rank": pc.tp_rank, "tp_size": pc.tp_size, "dp_rank": pc.dp_rank, "dp_size": pc.dp_size,
                 "local_num_experts": getattr(m, "local_num_experts", None),
                 "global_num_experts": getattr(m, "global_num_experts", None)}
            em = getattr(m, "expert_map", None)
            if em is not None:
                held = (em >= 0).nonzero().flatten().tolist()
                d["held_experts"] = [held[0], held[-1], len(held)] if held else []
            d["params"] = [(n, list(p.shape), str(p.dtype), bool(p.is_contiguous()))
                           for n, p in m.named_parameters(recurse=False)]
            return d
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--llm", default="{}")
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # in-process, so the profiler and the counters see the calls
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    import torch
    import vllm.model_executor.layers.fused_moe.experts.marlin_moe as marlin_moe
    import vllm.utils.humming as hum
    from vllm import LLM, SamplingParams

    calls = Counter()

    def wrap(mod, name, tag=None):
        if not hasattr(mod, name):
            return
        orig = getattr(mod, name)

        def f(*args, **kw):
            key = name if tag is None else tag(args, kw)
            calls[key] += 1
            return orig(*args, **kw)

        setattr(mod, name, f)

    # marlin_quant_input(x, quant_dtype): bound by name in marlin_moe, so patch it there
    wrap(marlin_moe, "marlin_quant_input", lambda args, kw: f"marlin_quant_input[{args[1] if len(args) > 1 else kw}]")
    wrap(hum, "may_process_input")  # imported at call time inside the Humming experts

    llm = LLM(model=a.model, enforce_eager=True, max_model_len=2048, gpu_memory_utilization=0.85, seed=0,
              **json.loads(a.llm))
    layers = llm.apply_model(inspect)[0]

    calls.clear()
    sp = SamplingParams(max_tokens=8, temperature=0)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        out = llm.generate([TEXT], sp, use_tqdm=False)
        torch.cuda.synchronize()
    kernels = []
    for e in prof.key_averages():
        t = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
        if t:
            kernels.append([e.key[:160], e.count, round(t, 1)])
    kernels.sort(key=lambda r: -r[2])
    gen_calls = dict(calls)
    lp = llm.generate([TEXT], SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0), use_tqdm=False)
    plp = [None if d is None else next(iter(d.values())).logprob for d in lp[0].prompt_logprobs]
    res = {"label": a.label, "model": a.model, "llm": json.loads(a.llm), "env": a.env,
           "gpu": torch.cuda.get_device_name(), "moe": layers["moe"], "dense_layer0": layers["dense_layer0"],
           "python_calls_generate_8_tokens": gen_calls, "cuda_kernels_generate_8_tokens": kernels[:40],
           "text": out[0].outputs[0].text, "prompt_logprob_sum": sum(x for x in plp if x is not None),
           "prompt_logprobs": plp}
    od = Path(os.environ.get("OUT", "."))
    json.dump(res, open(od / f"probe_{a.label}.json", "w"), indent=1, default=str)
    short = {k: res[k] for k in ("label", "moe", "python_calls_generate_8_tokens", "text", "prompt_logprob_sum")}
    short["top_kernels"] = [r[0][:80] for r in kernels[:12]]
    print("[probe] " + json.dumps(short, default=str), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
