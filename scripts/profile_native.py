"""Why is vLLM's own int8_per_token_head KV cache slow end to end? One arm per call:
pure-decode TPOT ((T(2L) - T(L)) / L, as in bench_e2e.py) at batch x ctx, then a torch-profiler
trace of a few decode-only engine steps of the same batch (delay_iterations skips the prefill).
Arms to compare: fa2_bf16 (FLASH_ATTN), triton_bf16 (TRITON_ATTN, bf16 cache), vllm_int8_pth
(TRITON_ATTN, int8_per_token_head), ours_int8. The engine log (cudagraph mode, capture sizes,
fallback warnings) is in output.log. Analyze with scripts/profile_native_analyze.py.
"""
import argparse
import json
import os
import random
import statistics
import time


def _cfg(worker):
    c = worker.vllm_config
    return {"cudagraph_mode": str(c.compilation_config.cudagraph_mode),
            "capture_sizes": (c.compilation_config.cudagraph_capture_sizes or [])[-5:],
            "max_num_batched_tokens": c.scheduler_config.max_num_batched_tokens,
            "attn_backend": str(getattr(worker.model_runner, "attn_backends", "")),
            "num_gpu_blocks": c.cache_config.num_gpu_blocks, "block_size": c.cache_config.block_size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--label", required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--llm", default="{}")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--delay", type=int, default=100, help="engine steps before the trace starts")
    ap.add_argument("--iters", type=int, default=12, help="engine steps traced")
    args = ap.parse_args()
    for kv in args.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    out = os.environ["OUT"]
    trace_dir = f"{out}/trace_{args.label}"
    kwargs = dict(max_model_len=32768, gpu_memory_utilization=0.9, seed=0, enable_prefix_caching=False,
                  max_num_seqs=256, disable_log_stats=False,
                  profiler_config={"profiler": "torch", "torch_profiler_dir": trace_dir,
                                   "torch_profiler_with_stack": False, "torch_profiler_use_gzip": True,
                                   "ignore_frontend": True})
    kwargs.update(json.loads(args.llm))
    llm = LLM(args.model, **kwargs)
    cfg = llm.collective_rpc(_cfg)[0]
    print(json.dumps({"label": args.label, **cfg}), flush=True)
    rng = random.Random(0)
    ps = [TokensPrompt(prompt_token_ids=[rng.randrange(1000, 100000) for _ in range(args.ctx)])
          for _ in range(args.batch)]

    def timed(max_tokens):
        t0 = time.perf_counter()
        llm.generate(ps, SamplingParams(max_tokens=max_tokens, ignore_eos=True, temperature=0), use_tqdm=False)
        return time.perf_counter() - t0

    llm.generate(ps[:4], SamplingParams(max_tokens=8), use_tqdm=False)
    timed(2)  # first call at this shape (JIT compiles)
    pairs = [(timed(args.out_len), timed(2 * args.out_len)) for _ in range(args.repeat)]
    samples = [1e3 * (b - a) / args.out_len for a, b in pairs]
    res = {"label": args.label, "ctx": args.ctx, "batch": args.batch, "cfg": cfg, "llm": json.loads(args.llm),
           "env": args.env, "tpot_pure_ms": statistics.median(samples), "samples_ms": samples}
    print(json.dumps(res), flush=True)
    # Decode-only steps: the batch's prefill takes about batch * ctx / max_num_batched_tokens steps.
    llm.start_profile(delay_iterations=args.delay, max_iterations=args.iters)
    t0 = time.perf_counter()
    llm.generate(ps, SamplingParams(max_tokens=args.delay + args.iters + 32, ignore_eos=True, temperature=0),
                 use_tqdm=False)
    res["profiled_run_s"] = time.perf_counter() - t0
    llm.stop_profile()
    time.sleep(5)
    res["prefill_steps_est"] = args.batch * args.ctx / cfg["max_num_batched_tokens"]
    with open(f"{out}/profile_{args.label}.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
