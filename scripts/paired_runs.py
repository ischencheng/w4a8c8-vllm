"""Paired comparison of two configurations that each have one or more gsm8k runs with per-question results.

    python3 scripts/paired_runs.py --a results/48-235b-bf16/bf16 --b results/49-235b-w4c8/a8c8_r1 results/49-235b-w4c8/a8c8_r2

Each run directory holds eval_wa.py's gsm8k_per_question.json. Per question, a configuration's score is the mean of
its runs (strict-match by default); the difference b - a is averaged over questions, and its 95% interval comes from a
bootstrap over questions (the same resampled questions for both sides, 10,000 draws, seed 0). Prints one JSON line.
"""
import argparse
import json
import random
from pathlib import Path


def load(d, metric):
    q = json.loads((Path(d) / "gsm8k_per_question.json").read_text())
    return {k: v[metric] for k, v in q.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--metric", default="strict-match")
    ap.add_argument("--iters", type=int, default=10000)
    a = ap.parse_args()
    ra = [load(d, a.metric) for d in a.a]
    rb = [load(d, a.metric) for d in a.b]
    keys = sorted(ra[0], key=int)
    assert all(set(r) == set(keys) for r in ra + rb), "runs cover different questions"
    ma = [sum(r[k] for r in ra) / len(ra) for k in keys]
    mb = [sum(r[k] for r in rb) / len(rb) for k in keys]
    d = [y - x for x, y in zip(ma, mb)]
    n = len(d)
    rng = random.Random(0)
    boot = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(a.iters))
    lo, hi = boot[int(0.025 * a.iters)], boot[int(0.975 * a.iters) - 1]
    print(json.dumps({"n": n, "runs_a": len(ra), "runs_b": len(rb), "mean_a": round(100 * sum(ma) / n, 2),
                      "mean_b": round(100 * sum(mb) / n, 2), "diff": round(100 * sum(d) / n, 2),
                      "ci95": [round(100 * lo, 2), round(100 * hi, 2)]}))


if __name__ == "__main__":
    main()
