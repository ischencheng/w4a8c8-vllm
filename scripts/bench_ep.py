"""Prefill time and decode time per step of a MoE configuration that may span several engines: one engine (TP, TP + EP),
coordinated DP ranks (DP + EP, kvq/dp.py) or independent replicas on separate GPUs.

    python3 scripts/bench_ep.py --model <ckpt> --label <arm> [--llm '{...}'] [--env K=V ...] \
        [--dp 2 [--replicas]] [--batch 2,32,128,512] [--ctx 1024] [--out-len 128] [--repeat 2]

The batch is the total over all engines; each engine gets batch / engines requests of ctx random tokens (distinct,
prefix caching off), as bench_e2e.py: timed with ignore_eos at max_tokens = 1 (prefill) and out_len (prefill + decode),
decode per step = (T(out_len) - T(1)) / (out_len - 1). Engines start each point together (a barrier) and the point's
time is the slowest engine's. --repeat measures each point that many times in a row on the same engine; the minimum
is reported, and every repeat is kept in the json. Writes $OUT/bench_ep_<label>.json, one "[bench_ep]" line per point.
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _kv(worker):
    cc = worker.vllm_config.cache_config
    return cc.num_gpu_blocks * cc.block_size


def engine(rank, size, a, barrier):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(a.model, max_model_len=a.ctx + a.out_len + 64, gpu_memory_utilization=0.85, seed=0,
              enable_prefix_caching=False, max_num_seqs=1024, **json.loads(a.llm))
    kv = llm.collective_rpc(_kv)[0]
    rng = random.Random(rank)
    sp = lambda n: SamplingParams(max_tokens=n, ignore_eos=True, temperature=0)  # noqa: E731
    warm = [TokensPrompt(prompt_token_ids=[rng.randrange(1000, 100000) for _ in range(a.ctx)]) for _ in range(8)]
    llm.generate(warm, sp(16), use_tqdm=False)
    res = {"rank": rank, "kv_tokens": kv, "points": []}
    for b in [int(x) for x in a.batch.split(",")]:
        n = b // size
        ps = [TokensPrompt(prompt_token_ids=[rng.randrange(1000, 100000) for _ in range(a.ctx)]) for _ in range(n)]
        reps = []
        for _ in range(a.repeat):
            row = {}
            for name, m in (("t1", 1), ("tn", a.out_len)):
                barrier.wait()
                t0 = time.perf_counter()
                llm.generate(ps, sp(m), use_tqdm=False)
                row[name] = time.perf_counter() - t0
            reps.append(row)
        res["points"].append({"batch": b, "per_engine": n, "reps": reps})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--llm", default="{}")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--dp", type=int, default=1)
    ap.add_argument("--replicas", action="store_true", help="independent engines on separate GPUs, not a DP group")
    ap.add_argument("--batch", default="2,32,128,512")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=2)
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    from kvq import dp

    barrier = mp.get_context("fork").Barrier(a.dp)
    if a.dp > 1:
        ranks = dp.run(engine, a.dp, a, barrier, coordinated=not a.replicas)
    else:
        ranks = [engine(0, 1, a, barrier)]
    out = {"label": a.label, "llm": json.loads(a.llm), "env": a.env, "dp": a.dp, "replicas": a.replicas,
           "ctx": a.ctx, "out_len": a.out_len, "kv_tokens_per_engine": [r["kv_tokens"] for r in ranks],
           "ranks": ranks, "points": []}
    for i, p in enumerate(ranks[0]["points"]):
        best = None
        for j in range(a.repeat):
            t1 = max(r["points"][i]["reps"][j]["t1"] for r in ranks)
            tn = max(r["points"][i]["reps"][j]["tn"] for r in ranks)
            cand = {"prefill_s": t1, "decode_ms_per_step": 1e3 * (tn - t1) / (a.out_len - 1)}
            if best is None or cand["decode_ms_per_step"] < best["decode_ms_per_step"]:
                best = cand
        row = {"batch": p["batch"], **{k: round(v, 4) for k, v in best.items()},
               "decode_tok_s": round(p["batch"] / (best["decode_ms_per_step"] / 1e3), 1)}
        out["points"].append(row)
        print("[bench_ep] " + json.dumps({"label": a.label, **row}), flush=True)
    with open(f"{os.environ.get('OUT', '.')}/bench_ep_{a.label}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
