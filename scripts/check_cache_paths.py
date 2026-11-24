"""Prefix caching and chunked prefill with the KV cache under test: greedy outputs of each path against a plain run.

    python3 scripts/check_cache_paths.py --label int8 --mode plain|prefix|chunk [--model M] [--env K=V ...] [--llm '{...}']
    python3 scripts/check_cache_paths.py --compare bf16 int8

256 GSM8K test questions behind one shared 5-shot prefix (the first 5 train examples, ~900 tokens, ~55 KV blocks),
greedy, up to 256 new tokens, plain-text prompts (no chat template), stop at the next "Question:".
  plain   prefix caching off, default scheduling (whole prompts in one step)
  prefix  prefix caching on, the prompt list run twice in one engine: pass 1 shares the 5-shot prefix between
          requests, pass 2 finds every full block of every prompt in the cache, so only the last partial block is
          prefilled and it attends to pages written by pass 1. The engine's prefix-cache counters are recorded.
  chunk   prefix caching off, max_num_batched_tokens 256 (each prompt prefilled in ~4 chunks, every later chunk
          attends to the earlier chunks' pages; decode and prefill rows share steps), max_num_seqs 64
Each mode is a fresh process. Writes $OUT/cache_paths_<label>_<mode>[_pass2].jsonl; --compare prints, per label,
accuracy and the fraction of outputs identical to that label's plain run, so BF16 gives the batching noise floor.
"""
import argparse
import json
import os
import sys
from pathlib import Path

N, MAX_TOKENS, SHOTS = 256, 256, 5


def prompts():
    from datasets import load_dataset

    train = load_dataset("openai/gsm8k", "main", split="train")
    prefix = "".join(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in train.select(range(SHOTS)))
    test = load_dataset("openai/gsm8k", "main", split="test").select(range(N))
    return [{"prompt": prefix + f"Question: {r['question']}\nAnswer:",
             "answer": r["answer"].split("####")[-1].strip().replace(",", "")} for r in test]


def correct(text, answer):
    from kvq import evaluate

    if "####" in text:
        text = text.split("####")[1].split("\n")[0]
    return evaluate.math_correct(text, answer)


def run(a):
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    from vllm import LLM, SamplingParams

    rows = prompts()
    mode = {"plain": {"enable_prefix_caching": False},
            "prefix": {"enable_prefix_caching": True, "disable_log_stats": False},
            "chunk": {"enable_prefix_caching": False, "max_num_batched_tokens": 256, "max_num_seqs": 64}}[a.mode]
    kwargs = dict(max_model_len=4096, gpu_memory_utilization=0.85, seed=0, **mode)
    kwargs.update(json.loads(a.llm))  # --llm may override the defaults (e.g. a larger model's memory utilization)
    llm = LLM(a.model, **kwargs)
    sp = SamplingParams(temperature=0, max_tokens=MAX_TOKENS, stop=["Question:"])
    out = Path(os.environ.get("OUT", "."))
    passes = 2 if a.mode == "prefix" else 1
    for p in range(passes):
        outs = llm.generate([r["prompt"] for r in rows], sp)
        res = [{"i": i, "text": o.outputs[0].text, "correct": correct(o.outputs[0].text, r["answer"]),
                "prompt_tokens": len(o.prompt_token_ids), "cached_tokens": o.num_cached_tokens}
               for i, (o, r) in enumerate(zip(outs, rows))]
        name = f"cache_paths_{a.label}_{a.mode}{'_pass2' if p else ''}"
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in res)
        cached = sum(r["cached_tokens"] or 0 for r in res)
        total = sum(r["prompt_tokens"] for r in res)
        print(f"[cache_paths] {name}: acc {sum(r['correct'] for r in res) / len(res):.4f}, "
              f"cached prompt tokens {cached}/{total} ({cached / total:.1%})", flush=True)


def compare(labels):
    out = Path(os.environ.get("OUT", "."))
    table = {}
    for lb in labels:
        def load(name):
            p = out / f"cache_paths_{lb}_{name}.jsonl"
            return [json.loads(x) for x in open(p)] if p.exists() else None

        plain = load("plain")
        table[lb] = {}
        for name in ("plain", "prefix", "prefix_pass2", "chunk"):
            rows = load(name)
            if rows is None or plain is None:
                continue
            same = sum(a["text"] == b["text"] for a, b in zip(rows, plain))
            table[lb][name] = {"acc": round(sum(r["correct"] for r in rows) / len(rows), 4),
                               "identical_to_plain": round(same / len(rows), 4),
                               "cached_frac": round(sum(r["cached_tokens"] or 0 for r in rows)
                                                    / sum(r["prompt_tokens"] for r in rows), 4)}
    print(json.dumps(table, indent=1))
    with open(out / "cache_paths_compare.json", "w") as f:
        json.dump(table, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--label")
    ap.add_argument("--mode", choices=["plain", "prefix", "chunk"])
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--llm", default="{}")
    ap.add_argument("--compare", nargs="+")
    a = ap.parse_args()
    if a.compare:
        compare(a.compare)
    else:
        run(a)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
