"""Accuracy of one W/A x C configuration, the way project 5 measured its ladder (copied from
../wa-quant scripts/eval.py), so W4A8C8 numbers line up with project 5's.

    python3 scripts/eval_wa.py --model /wq/ckpt/w4a8ch_sq0.3_pack --label w4a8c8 \
        --llm '{"linear_backend": "humming", "kv_cache_dtype": "int8_static", "attention_config": {"backend": "CUSTOM"}}'

(KVQ_SCALES etc. as in scripts/kvq_env.sh.)

Tasks follow the doc's Part 7.2, with full sets instead of --limit (gsm8k 1319 questions
at 5-shot, all of MMLU at 5-shot, wikitext word perplexity). One vLLM engine serves all
three tasks.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

TASKS = {"gsm8k": 5, "mmlu": 5, "mmlu_lmeval": 5, "wikitext": 0}


def pick(res: dict, task: str) -> dict:
    out = {}
    for k, v in res["results"].items():
        if k == task or (task == "mmlu" and k == "mmlu"):
            out = {m: v[m] for m in v if isinstance(v[m], (int, float)) and "stderr" not in m}
            out.update({m: v[m] for m in v if "stderr" in m and isinstance(v[m], (int, float))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tasks", default="gsm8k,mmlu,wikitext")
    ap.add_argument("--limit", type=float, default=None)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--llm", default="{}", help="extra vLLM LLM kwargs as JSON")
    a = ap.parse_args()

    from lm_eval import simple_evaluate
    from lm_eval.models.vllm_causallms import VLLM

    out_dir = Path(os.environ.get("OUT", ".")) / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = json.loads(a.llm)
    t0 = time.time()
    lm = VLLM(pretrained=a.model, add_bos_token=True, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, seed=1234, batch_size="auto", **extra)
    load_s = time.time() - t0
    summary = {"label": a.label, "model": a.model, "llm_kwargs": extra, "load_s": round(load_s, 1)}
    for task in a.tasks.split(","):
        t1 = time.time()
        if task == "mmlu":  # waq/mmlu_fast.py: same contexts and acc as lm-eval, ~50x faster
            from waq import mmlu_fast

            r = mmlu_fast.run(lm.model, lm.tokenizer, limit=None if a.limit is None else int(a.limit),
                              max_len=a.max_model_len)
            json.dump(r, open(out_dir / "mmlu.json", "w"))
            summary["mmlu"] = {"acc": r["acc"], "n": r["n"]}
            summary["mmlu_s"] = round(time.time() - t1, 1)
            print(f"[eval] {a.label} mmlu: {summary['mmlu']} ({summary['mmlu_s']}s)", flush=True)
            json.dump(summary, open(out_dir / "summary.json", "w"), indent=1, default=str)
            continue
        res = simple_evaluate(model=lm, tasks=["mmlu" if task == "mmlu_lmeval" else task],
                              num_fewshot=TASKS[task], limit=a.limit,
                              log_samples=task in ("mmlu_lmeval", "gsm8k"),
                              bootstrap_iters=1000 if task == "gsm8k" else 0)
        summary[task] = pick(res, "mmlu" if task == "mmlu_lmeval" else task)
        if task == "mmlu_lmeval":  # per-doc predictions, to check waq/mmlu_fast.py against
            preds = []
            for sub, samples in res["samples"].items():
                for smp in samples:
                    ll = [r[0] for r in smp["filtered_resps"]]
                    preds.append([sub, smp["doc_id"], max(range(len(ll)), key=lambda i: float(ll[i])),
                                  int(smp["target"])])
            json.dump(preds, open(out_dir / "mmlu_lmeval_preds.json", "w"))
        if task == "gsm8k":  # per-question correctness, for paired flip counts (scripts/flips_wa.py)
            per_q = {}
            for smp in res["samples"]["gsm8k"]:
                per_q.setdefault(smp["doc_id"], {})[smp["filter"]] = smp["exact_match"]
            json.dump(per_q, open(out_dir / "gsm8k_per_question.json", "w"))
        summary[f"{task}_s"] = round(time.time() - t1, 1)
        print(f"[eval] {a.label} {task}: {summary[task]} ({summary[f'{task}_s']}s)", flush=True)
        json.dump(res["results"], open(out_dir / f"{task}.json", "w"), indent=1, default=str)
        json.dump(summary, open(out_dir / "summary.json", "w"), indent=1, default=str)
    print("[eval] SUMMARY " + json.dumps(summary, default=str), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
