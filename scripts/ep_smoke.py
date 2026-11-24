"""Does a MoE configuration run under expert parallelism, on which kernel path, and does it still answer gsm8k?

    python3 scripts/ep_smoke.py --model <ckpt> --label <arm> [--llm '{...}'] [--env K=V ...] [--dp 2] [--n 300]

One engine (or, with --dp N, N coordinated DP ranks through kvq/dp.py, each with enable_expert_parallel taken from
--llm). Per engine:
  1. inside every worker (apply_model, so it also works in TP / EP worker processes; that needs
     VLLM_ALLOW_INSECURE_SERIALIZATION=1, set here): the first MoE layer as built (probe_moe.inspect: quant method,
     expert class, Humming's input_quant_mode per sublayer, dense layer-0 schemes) plus the EP view: ep / tp rank and
     size, local and global expert counts, which global experts this rank holds, and every parameter of the expert
     module with shape, dtype and contiguity (what EPLB's weight shuffling would move)
  2. gsm8k test questions [0, n) in capture_routing.py's 5-shot format, greedy, 256 tokens: strict accuracy and the
     answers, to compare configurations question by question
  3. the routing of those requests (enable_return_routed_experts) to /cache/routing/<label>_gsm8k_smoke.npz, to
     check that the routing statistics under EP match the single-GPU capture
Writes $OUT/ep_smoke_<label>.json and prints one "[ep_smoke]" line per DP rank.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def moe_inspect(model):
    """probe_moe.inspect, imported inside the worker. vLLM's EngineCore re-pickles the function for the TP / EP workers
    with cloudpickle, which sends a module-level function of an importable module by reference and then refuses the
    by-value copy that arrived from the frontend; a function of __main__ always goes by value."""
    import probe_moe  # the workers inherit sys.path, which has scripts/

    return probe_moe.inspect(model)


def ep_view(model):
    """Runs inside the worker; plain Python values only (defined in __main__, so cloudpickle sends it by value)."""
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


def engine(dp_rank, dp_size, a):
    import numpy as np
    from capture_routing import gsm8k_correct, gsm8k_prompts
    from kvq import dp
    from vllm import LLM, SamplingParams

    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, enable_prefix_caching=True,
              enable_return_routed_experts=True, **json.loads(a.llm))
    res = {"dp_rank": dp_rank, "dp_size": dp_size,
           "workers": [{"inspect": i, "ep": e} for i, e in zip(llm.apply_model(moe_inspect),
                                                                llm.apply_model(ep_view))]}
    prompts, gold = gsm8k_prompts(a.n)
    idx = dp.shard(list(range(len(prompts))), dp_rank, dp_size)
    t0 = time.perf_counter()
    outs = llm.generate([prompts[i] for i in idx], SamplingParams(temperature=0, max_tokens=256, stop=["Question:"]))
    res["gen_s"] = time.perf_counter() - t0
    res["answers"] = {i: o.outputs[0].text for i, o in zip(idx, outs)}
    res["correct"] = {i: gsm8k_correct(o.outputs[0].text, gold[i]) for i, o in zip(idx, outs)}
    rs = [o.outputs[0].routed_experts for o in outs]
    if all(r is not None for r in rs):
        os.makedirs("/cache/routing", exist_ok=True)
        path = f"/cache/routing/{a.label}_gsm8k_smoke_dp{dp_rank}.npz"
        np.savez(path, experts=np.concatenate([np.asarray(r, dtype=np.uint8) for r in rs]),
                 prompt_len=np.array([len(o.prompt_token_ids) for o in outs]),
                 rows=np.array([r.shape[0] for r in rs]),
                 generated=np.array([len(o.outputs[0].token_ids) for o in outs]))
        res["routing"] = path
    else:
        res["routing"] = f"missing for {sum(r is None for r in rs)} of {len(rs)} requests"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--llm", default="{}")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--dp", type=int, default=1)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from kvq import dp

    ranks = dp.run(engine, a.dp, a, coordinated=True) if a.dp > 1 else [engine(0, 1, a)]
    correct = {i: c for r in ranks for i, c in r["correct"].items()}
    out = {"label": a.label, "llm": json.loads(a.llm), "env": a.env, "dp": a.dp, "n": len(correct),
           "gsm8k_strict": sum(correct.values()) / max(len(correct), 1), "ranks": ranks}
    with open(f"{os.environ.get('OUT', '.')}/ep_smoke_{a.label}.json", "w") as f:
        json.dump(out, f, indent=1, default=str)
    for r in ranks:
        w = r["workers"]
        print("[ep_smoke] " + json.dumps({
            "label": a.label, "dp_rank": r["dp_rank"], "acc": round(out["gsm8k_strict"], 4), "n": out["n"],
            "gen_s": round(r["gen_s"], 1), "routing": r["routing"],
            "workers": [{"experts": x["inspect"]["moe"] and x["inspect"]["moe"].get("experts"),
                         "humming": x["inspect"]["moe"] and x["inspect"]["moe"].get("humming"),
                         "ep": {k: x["ep"].get(k) for k in ("use_ep", "ep_rank", "ep_size", "tp_rank", "tp_size",
                                                             "local_num_experts", "held_experts")} if x["ep"] else None}
                        for x in w]}, default=str), flush=True)


if __name__ == "__main__":
    main()
