"""Router top-k expert ids of every token of a MoE model on a workload, for the offline EP load simulation
(scripts/ep_load_sim.py). Uses vLLM 0.33's own capture (enable_return_routed_experts: logical expert ids, taken in
BaseRouter before any EPLB mapping, written to a GPU buffer so CUDA graphs keep capturing; needs Model Runner V2 and
prefix caching).

    python3 scripts/capture_routing.py --model <ckpt> --label <arm> --workload gsm8k|chat|code [--n N]
        [--max-tokens 256] [--llm '{...}'] [--env K=V ...]

Workloads (greedy):
  gsm8k  test questions in the 5-shot "Question: ... Answer:" format of lm-eval's gsm8k task (the first five train
         examples as shots), stop at "Question:", as eval_wa.py runs it
  chat   first user turns of HuggingFaceH4/ultrachat_200k test_sft (seeded sample), chat template, non-thinking
  code   openai_humaneval prompts, raw completion
Writes /cache/routing/<label>_<workload>.npz (experts uint8 [rows, layers, topk] of all requests concatenated,
prompt_len [n], rows [n]) and $OUT/routing_<label>_<workload>.json (shapes, checks, wall time). The first check is
rows == prompt_len + generated - 1 per request, including prompts whose prefix came from the prefix cache.
"""
import argparse
import json
import os
import random
import re
import time

GSM_SHOTS = 5


def gsm8k_prompts(n, offset=0):
    from datasets import load_dataset

    train = load_dataset("openai/gsm8k", "main", split="train")
    test = load_dataset("openai/gsm8k", "main", split="test")
    shots = "".join(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in train.select(range(GSM_SHOTS)))
    rows = list(test)[offset:offset + n] if n else list(test)[offset:]
    return [shots + f"Question: {r['question']}\nAnswer:" for r in rows], [r["answer"] for r in rows]


def gsm8k_correct(text, gold):
    m = re.search(r"#### (\-?[0-9\.\,]+)", text)
    want = gold.split("####")[-1].strip().replace(",", "")
    return bool(m) and m.group(1).replace(",", "").rstrip(".") == want


def chat_messages(n):
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft")
    idx = random.Random(0).sample(range(len(ds)), n)
    return [[{"role": "user", "content": ds[i]["messages"][0]["content"]}] for i in idx]


def code_prompts(n):
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    rows = list(ds)[:n] if n else list(ds)
    return [r["prompt"] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--workload", required=True, choices=["gsm8k", "chat", "code"])
    ap.add_argument("--n", type=int, default=0, help="number of requests (0 = the whole set; chat needs a number)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--llm", default="{}")
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    import numpy as np
    from vllm import LLM, SamplingParams

    kwargs = dict(max_model_len=4096, gpu_memory_utilization=0.85, seed=0, enable_prefix_caching=True,
                  enable_return_routed_experts=True)
    kwargs.update(json.loads(a.llm))
    llm = LLM(a.model, **kwargs)
    t0 = time.perf_counter()
    if a.workload == "gsm8k":
        prompts, _ = gsm8k_prompts(a.n)
        outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=a.max_tokens, stop=["Question:"]))
    elif a.workload == "chat":
        tok = llm.get_tokenizer()
        msgs = chat_messages(a.n or 512)
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for m in msgs]
        prompts = [p for p in prompts if len(tok(p).input_ids) <= 2048]
        outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=a.max_tokens))
    else:
        prompts = code_prompts(a.n)
        outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=a.max_tokens))
    wall = time.perf_counter() - t0
    ex, plen, rows, gen, bad = [], [], [], [], 0
    for o in outs:
        r = o.outputs[0].routed_experts
        p, g = len(o.prompt_token_ids), len(o.outputs[0].token_ids)
        if r is None:
            bad += 1
            continue
        ex.append(np.asarray(r, dtype=np.uint8))
        plen.append(p)
        rows.append(r.shape[0])
        gen.append(g)
    plen, rows, gen = np.array(plen), np.array(rows), np.array(gen)
    experts = np.concatenate(ex)
    os.makedirs("/cache/routing", exist_ok=True)
    path = f"/cache/routing/{a.label}_{a.workload}.npz"
    np.savez(path, experts=experts, prompt_len=plen, rows=rows, generated=gen)
    meta = {"label": a.label, "workload": a.workload, "model": a.model, "llm": json.loads(a.llm), "env": a.env,
            "requests": len(outs), "missing_routing": bad, "path": path, "shape": list(experts.shape),
            "rows_match_prompt_plus_gen_minus_1": int((rows == plen + gen - 1).sum()),
            "rows_diff_examples": [(int(r), int(p), int(g)) for r, p, g in zip(rows, plen, gen) if r != p + g - 1][:5],
            "max_expert_id": int(experts.max()), "mean_prompt_len": float(plen.mean()),
            "mean_generated": float(gen.mean()), "wall_s": wall}
    with open(f"{os.environ.get('OUT', '.')}/routing_{a.label}_{a.workload}.json", "w") as f:
        json.dump(meta, f, indent=1)
    print("[routing] " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
