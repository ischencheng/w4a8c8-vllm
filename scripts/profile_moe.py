"""Where the time of a MoE model's engine step goes: torch-profiler traces of the prefill steps and of a window of
decode steps for one batch, per configuration (BF16, W4A16, W4A8, ...). Analyze with scripts/profile_moe_analyze.py.

    python3 scripts/profile_moe.py --model <ckpt> --label <arm> [--llm '{...}'] [--env K=V ...] \
        [--ctx 1024] [--batch 64] [--delay 16] [--iters 12]

One engine per call. Random-token prompts (no prefix sharing), ignore_eos, greedy. The same batch is run once at each
shape before tracing (Humming / Triton compile on first use). Prefill window: the whole batch with max_tokens=1, all
its engine steps traced. Decode window: the batch again, tracing `iters` steps after `delay` steps past the prefill
(as scripts/profile_native.py). Traces go to $OUT/trace_<label>/ (file names start with prefill / decode); $OUT/profile_<label>.json keeps the engine config
and the wall times of the traced runs.
"""
import argparse
import glob
import json
import math
import os
import random
import time


def _cfg(worker):
    c = worker.vllm_config
    return {"cudagraph_mode": str(c.compilation_config.cudagraph_mode),
            "max_num_batched_tokens": c.scheduler_config.max_num_batched_tokens,
            "max_num_seqs": c.scheduler_config.max_num_seqs,
            "num_gpu_blocks": c.cache_config.num_gpu_blocks, "block_size": c.cache_config.block_size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--llm", default="{}")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--delay", type=int, default=16, help="decode steps after the prefill before the trace starts")
    ap.add_argument("--iters", type=int, default=12, help="decode steps traced")
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    out = os.environ.get("OUT", ".")
    trace_dir = f"{out}/trace_{a.label}"
    kwargs = dict(max_model_len=4096, gpu_memory_utilization=0.85, seed=0, enable_prefix_caching=False,
                  max_num_seqs=256,
                  profiler_config={"profiler": "torch", "torch_profiler_dir": trace_dir,
                                   "torch_profiler_with_stack": False, "torch_profiler_use_gzip": True,
                                   "ignore_frontend": True})
    kwargs.update(json.loads(a.llm))
    llm = LLM(a.model, **kwargs)
    cfg = llm.collective_rpc(_cfg)[0]
    rng = random.Random(0)
    ps = [TokensPrompt(prompt_token_ids=[rng.randrange(1000, 100000) for _ in range(a.ctx)]) for _ in range(a.batch)]
    prefill_steps = math.ceil(a.batch * a.ctx / cfg["max_num_batched_tokens"])
    sp = lambda n: SamplingParams(max_tokens=n, ignore_eos=True, temperature=0)  # noqa: E731

    llm.generate(ps, sp(a.delay + prefill_steps + a.iters + 8), use_tqdm=False)  # warm up both shapes
    res = {"label": a.label, "model": a.model, "llm": json.loads(a.llm), "env": a.env, "ctx": a.ctx,
           "batch": a.batch, "cfg": cfg, "prefill_steps_est": prefill_steps}

    def traced(name, n_tokens, **prof):
        before = set(glob.glob(f"{trace_dir}/**/*.json*", recursive=True))
        llm.start_profile(profile_prefix=name, **prof)
        t0 = time.perf_counter()
        llm.generate(ps, sp(n_tokens), use_tqdm=False)
        res[f"{name}_run_s"] = time.perf_counter() - t0
        llm.stop_profile()
        time.sleep(5)
        new = sorted(set(glob.glob(f"{trace_dir}/**/*.json*", recursive=True)) - before)
        res[f"{name}_traces"] = [os.path.relpath(f, trace_dir) for f in new]

    traced("prefill", 1)
    traced("decode", prefill_steps + a.delay + a.iters + 8, delay_iterations=prefill_steps + a.delay,
           max_iterations=a.iters)
    with open(f"{out}/profile_{a.label}.json", "w") as f:
        json.dump(res, f, indent=1)
    print("[profile_moe] " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
