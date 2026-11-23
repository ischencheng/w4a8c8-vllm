"""Paired GSM8K comparison of two eval_wa.py runs: questions each one gets right that the other
misses, and a two-sided sign test on those flips (the questions both get right or both miss
carry no information about which configuration is better).

    python3 scripts/flips_wa.py results/<run>/<label_a> results/<run>/<label_b> [--filter strict-match]
"""
import argparse
import json
from math import comb
from pathlib import Path


def sign_test(plus: int, minus: int) -> float:
    n, k = plus + minus, min(plus, minus)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--filter", default="strict-match")
    a = ap.parse_args()
    qa = json.load(open(Path(a.a) / "gsm8k_per_question.json"))
    qb = json.load(open(Path(a.b) / "gsm8k_per_question.json"))
    keys = sorted(set(qa) & set(qb), key=int)
    ra = [qa[k][a.filter] for k in keys]
    rb = [qb[k][a.filter] for k in keys]
    plus = sum(1 for x, y in zip(ra, rb) if y and not x)   # b right, a wrong
    minus = sum(1 for x, y in zip(ra, rb) if x and not y)  # a right, b wrong
    out = {"n": len(keys), "acc_a": sum(ra) / len(keys), "acc_b": sum(rb) / len(keys),
           "b_gains": plus, "b_losses": minus, "sign_test_p": sign_test(plus, minus)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
