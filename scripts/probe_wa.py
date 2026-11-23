"""(Copied from ../wa-quant scripts/probe_path.py at c3435d8.) Which scheme and kernel vLLM picked for every Linear, and whether activations are
really quantized (doc 6.4 "how to confirm which path").

    python scripts/probe_path.py --model /cache/ckpt/w4a8_sq0.5 --label w4a8_sq0.5 \
        [--llm '{"linear_backend": "humming"}'] [--env VLLM_DISABLED_KERNELS=...]

Runs the engine in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0) and eager, so the counters
on vllm._custom_ops see every call. Humming quantizes activations inside its own op,
so for Humming layers the evidence is layer_config.input_quant_mode instead.
Also saves prompt logprobs of a fixed text so two configs can be compared.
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
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    import vllm._custom_ops as ops
    import vllm.utils.humming as hum
    from vllm import LLM, SamplingParams

    counts = Counter()

    def wrap(mod, name):
        if not hasattr(mod, name):
            return
        orig = getattr(mod, name)

        def f(*args, **kw):
            counts[name] += 1
            return orig(*args, **kw)

        setattr(mod, name, f)

    for n in ["scaled_int8_quant", "cutlass_scaled_mm", "cutlass_scaled_mm_azp", "machete_mm",
              "gptq_marlin_gemm", "marlin_gemm", "cutlass_w4a8_mm"]:
        wrap(ops, n)
    wrap(hum, "humming_forward")

    llm = LLM(model=a.model, enforce_eager=True, max_model_len=2048, gpu_memory_utilization=0.6,
              seed=0, **json.loads(a.llm))

    def inspect(model):
        rows = {}
        for name, m in model.named_modules():
            scheme = getattr(m, "scheme", None)
            qm = getattr(m, "quant_method", None)
            if scheme is None and qm is None:
                continue
            kernel = getattr(scheme, "kernel", None) if scheme is not None else None
            info = {"quant_method": type(qm).__name__ if qm is not None else None,
                    "scheme": type(scheme).__name__ if scheme is not None else None,
                    "kernel": type(kernel).__name__ if kernel is not None else None}
            lc = getattr(kernel, "layer_config", None)
            if lc is not None:
                mode = getattr(lc, "input_quant_mode", None)
                info["humming_input_quant"] = str(mode)
                info["humming_should_quantize"] = bool(getattr(mode, "should_quantize", False))
            for p in ("weight", "weight_packed"):
                if hasattr(m, p):
                    t = getattr(m, p)
                    info[f"{p}_dtype_shape"] = [str(t.dtype), list(t.shape)]
            rows[name] = info
        return rows

    layers = llm.apply_model(inspect)[0]
    # one decoder layer is enough to show the pattern; keep all for the record
    summary = Counter((v["scheme"], v["kernel"], v.get("humming_input_quant")) for v in layers.values()
                      if v["scheme"])
    counts.clear()
    sp = SamplingParams(max_tokens=8, temperature=0)
    out = llm.generate([TEXT], sp)
    gen_counts = dict(counts)
    counts.clear()
    lp = llm.generate([TEXT], SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0))
    plp = [None if d is None else next(iter(d.values())).logprob for d in lp[0].prompt_logprobs]
    res = {"label": a.label, "model": a.model, "llm": json.loads(a.llm), "env": a.env,
           "scheme_kernel_counts": [[*k, n] for k, n in summary.items()],
           "op_calls_generate_8_tokens": gen_counts,
           "text": out[0].outputs[0].text,
           "prompt_logprob_sum": sum(x for x in plp if x is not None),
           "prompt_logprobs": plp,
           "layer0": {k: v for k, v in layers.items() if ".layers.0." in k}}
    print(json.dumps({k: v for k, v in res.items() if k not in ("prompt_logprobs", "layer0")},
                     indent=1, default=str))
    od = Path(os.environ.get("OUT", "."))
    json.dump(res, open(od / f"probe_{a.label}.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
