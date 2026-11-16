"""Compare a baseline and a candidate eval run of the same task (the .jsonl files run_eval.py writes).

    python3 scripts/eval_summary.py results/26-x/eval_qwen_bf16_mmlu.jsonl results/26-x/eval_qwen_int8_mmlu.jsonl

Greedy runs (one sample per prompt): accuracy, flips (gained / lost) and identical outputs, plus
per category when the rows carry one. Sampled runs (k samples per prompt): avg@k, the per-problem
solve rates, and a paired bootstrap over problems for the candidate - baseline difference.
"""
import json
import random
import sys
from collections import defaultdict


def load(path):
    return [json.loads(line) for line in open(path)]


def grouped(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["id"]].append(r)
    return g


def summarize(a_path, b_path, boot=10000, seed=0):
    a, b = load(a_path), load(b_path)
    ga, gb = grouped(a), grouped(b)
    assert ga.keys() == gb.keys(), "runs cover different prompts"
    ids = list(ga)
    k = len(ga[ids[0]])
    res = {"a": a_path, "b": b_path, "prompts": len(ids), "samples_per_prompt": k,
           "acc_a": sum(r["correct"] for r in a) / len(a), "acc_b": sum(r["correct"] for r in b) / len(b),
           "mean_tokens_a": sum(r["tokens"] for r in a) / len(a), "mean_tokens_b": sum(r["tokens"] for r in b) / len(b),
           "truncated_a": sum(r.get("truncated", False) for r in a),
           "truncated_b": sum(r.get("truncated", False) for r in b)}
    if k == 1:
        res["gained"] = sum((not ga[i][0]["correct"]) and gb[i][0]["correct"] for i in ids)
        res["lost"] = sum(ga[i][0]["correct"] and not gb[i][0]["correct"] for i in ids)
        res["identical_outputs"] = sum(ga[i][0]["text"] == gb[i][0]["text"] for i in ids) / len(ids)
        if "category" in a[0]:
            cats = sorted({r["category"] for r in a})
            res["by_category"] = {}
            for c in cats:
                cid = [i for i in ids if ga[i][0]["category"] == c]
                res["by_category"][c] = {
                    "n": len(cid), "acc_a": sum(ga[i][0]["correct"] for i in cid) / len(cid),
                    "acc_b": sum(gb[i][0]["correct"] for i in cid) / len(cid),
                    "gained": sum((not ga[i][0]["correct"]) and gb[i][0]["correct"] for i in cid),
                    "lost": sum(ga[i][0]["correct"] and not gb[i][0]["correct"] for i in cid)}
        if "pred" in a[0]:
            res["unparsed_a"] = sum(r["pred"] is None for r in a)
            res["unparsed_b"] = sum(r["pred"] is None for r in b)
    else:
        ra = {i: sum(r["correct"] for r in ga[i]) / len(ga[i]) for i in ids}
        rb = {i: sum(r["correct"] for r in gb[i]) / len(gb[i]) for i in ids}
        res["per_problem_a"] = ra
        res["per_problem_b"] = rb
        res["pass_at_k_a"] = sum(ra[i] > 0 for i in ids) / len(ids)
        res["pass_at_k_b"] = sum(rb[i] > 0 for i in ids) / len(ids)
        # Sample-to-sample spread of avg@1 within each run: accuracy of the j-th sample of every problem.
        res["avg1_by_sample_a"] = [sum(ga[i][j]["correct"] for i in ids) / len(ids) for j in range(k)]
        res["avg1_by_sample_b"] = [sum(gb[i][j]["correct"] for i in ids) / len(ids) for j in range(k)]
        rng = random.Random(seed)
        diffs = []
        for _ in range(boot):
            s = [rng.choice(ids) for _ in ids]
            diffs.append(sum(rb[i] - ra[i] for i in s) / len(s))
        diffs.sort()
        res["diff_b_minus_a"] = sum(rb[i] - ra[i] for i in ids) / len(ids)
        res["diff_ci95"] = [diffs[int(0.025 * boot)], diffs[int(0.975 * boot) - 1]]
    return res


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1], sys.argv[2]), indent=1))
