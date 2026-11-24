"""Accuracy run: one model configuration on one task.

    python3 scripts/run_eval.py --task gsm8k --n 250 --label fa2
    python3 scripts/run_eval.py --task gsm8k --n 250 --label ref --env KVQ_ATTN=ref

Tasks: gsm8k, aime24, aime25 (\\boxed answers), mmlu, gpqa (zero-shot chain of thought, "Answer: X"),
humaneval (pass@1: the answer's code runs the benchmark's tests in a fresh interpreter).

--env entries are exported before vLLM starts, so the kvq plugin sees them in
every worker process. --dp N runs N data-parallel engines (kvq/dp.py), each on its share of the
questions. Writes $OUT/eval_<label>_<task>.json (+ .jsonl outputs).
"""
import argparse
import json
import os
import time


def generate(dp_rank, dp_size, args, rows, kwargs):
    """One engine's outputs for its share of rows: (row, completions, token counts), spec-decode metrics."""
    from vllm import LLM, SamplingParams

    from kvq import data, dp

    rows = dp.shard(rows, dp_rank, dp_size)
    llm = LLM(args.model, **kwargs)
    sp = SamplingParams(temperature=args.temperature, top_p=0.95 if args.temperature > 0 else 1.0,
                        max_tokens=args.max_tokens, n=args.samples, seed=args.sample_seed)
    outs = llm.chat([data.messages(args.task, r) for r in rows], sp, chat_template_kwargs=data.chat_kwargs())
    done = [(r, [(c.text, len(c.token_ids), c.finish_reason) for c in o.outputs]) for r, o in zip(rows, outs)]
    spec = {}
    try:
        for m in llm.get_metrics():
            if "spec_decode" in m.name:
                spec[m.name] = getattr(m, "value", None) if not hasattr(m, "values") else m.values
    except Exception as e:  # noqa: BLE001 - metrics are optional
        spec["error"] = repr(e)
    return done, spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--task", default="gsm8k", choices=["gsm8k", "aime24", "aime25", "mmlu", "gpqa", "humaneval", "ceval"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--samples", type=int, default=1, help="samples per prompt (temperature > 0)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--sample-seed", type=int, default=0, help="seed of the first sample (vLLM uses seed + i for sample i)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--label", required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--llm", default="{}", help="extra LLM(...) kwargs as JSON")
    ap.add_argument("--dp", type=int, default=1, help="offline data parallel engines")
    ap.add_argument("--order-seed", type=int, default=None,
                    help="shuffle the prompts before generation: same inputs, different batches (noise control)")
    args = ap.parse_args()
    for kv in args.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v

    from kvq import data, dp, evaluate

    rows = data.load(args.task, args.n)
    if args.order_seed is not None:
        import random

        random.Random(args.order_seed).shuffle(rows)
    # disable_log_stats=False: offline LLM turns stats off by default, and get_metrics() (spec-decode
    # acceptance counters) then raises "Stat logging disabled".
    kwargs = dict(max_model_len=args.max_model_len, gpu_memory_utilization=0.85, seed=0, disable_log_stats=False)
    kwargs.update(json.loads(args.llm))
    t0 = time.time()
    if args.dp > 1:
        ranks = dp.run(generate, args.dp, args, rows, kwargs, coordinated=kwargs.get("enable_expert_parallel", False),
                       gpus_per_rank=kwargs.get("tensor_parallel_size", 1) * kwargs.get("pipeline_parallel_size", 1))
        done, spec = [d for rank, _ in ranks for d in rank], {}
    else:
        done, spec = generate(0, 1, args, rows, kwargs)
    wall = time.time() - t0  # with --dp this includes starting the engines
    items = []
    for r, outs in done:
        for text, n, finish in outs:
            item = {"id": r["id"], "answer": r["answer"], "tokens": n, "truncated": finish == "length", "text": text}
            if args.task in ("mmlu", "gpqa", "ceval"):
                item["pred"] = evaluate.choice_pred(text)
                item["correct"] = item["pred"] == r["answer"]
                item["category"] = r["category"]
            elif args.task != "humaneval":
                item["correct"] = evaluate.math_correct(text, r["answer"])
            items.append(item)
    if args.task == "humaneval":
        from concurrent.futures import ThreadPoolExecutor

        by_id = {r["id"]: r for r in rows}
        with ThreadPoolExecutor(16) as pool:
            runs = list(pool.map(lambda i: evaluate.run_program(evaluate.humaneval_program(by_id[i["id"]], i["text"])),
                                 items))
        for i, (ok, err) in zip(items, runs):
            i["correct"], i["error"] = ok, "" if ok else err
    acc = sum(i["correct"] for i in items) / len(items)
    res = {"label": args.label, "task": args.task, "model": args.model, "n_prompts": len(rows),
           "n_samples": len(items), "accuracy": acc, "wall_s": wall, "dp": args.dp,
           "gen_tokens": sum(i["tokens"] for i in items), "truncated": sum(i["truncated"] for i in items),
           "sampling": {"temperature": args.temperature, "samples": args.samples, "max_tokens": args.max_tokens},
           "env": args.env, "llm": kwargs}
    if args.task in ("mmlu", "gpqa", "ceval"):
        res["unparsed"] = sum(i["pred"] is None for i in items)
        cats = sorted({i["category"] for i in items})
        res["by_category"] = {c: {"n": sum(i["category"] == c for i in items),
                                  "accuracy": sum(i["correct"] for i in items if i["category"] == c)
                                  / sum(i["category"] == c for i in items)} for c in cats}
    if spec:
        res["spec_decode"] = spec
    print(json.dumps(res, indent=1))
    out = os.environ["OUT"]
    with open(f"{out}/eval_{args.label}_{args.task}.json", "w") as f:
        json.dump(res, f, indent=1)
    with open(f"{out}/eval_{args.label}_{args.task}.jsonl", "w") as f:
        for i in items:
            f.write(json.dumps(i) + "\n")


if __name__ == "__main__":
    main()
