"""Teacher-forced NLL along long sequences, by position, for one KV configuration.

    python3 scripts/eval_long_nll.py --label bf16
    python3 scripts/eval_long_nll.py --label pair --env KVQ_SCALES=... --env KVQ_CFG=B_channel --llm '{...}'
    python3 scripts/eval_long_nll.py --compare bf16 smooth pair

Documents: --wikitext N chunks of --tokens tokens cut from wikitext-103 test (one running text), plus the
bf16 DeepSeek-R1-Distill AIME answers in --chains (jsonl, first sample per problem) that are at least
--min-chain tokens long under this model's tokenizer, cut at --tokens. Raw text, no chat template.
Each run saves the per-token log-probabilities to $OUT/long_nll_<label>.pt; --compare reads those of
several labels and writes the mean NLL per position bucket and its difference to the first label
($OUT/long_nll_compare.json).
"""
import argparse
import json
import os

BUCKETS = [0, 1024, 2048, 4096, 8192, 16384, 32768]


def documents(tok, args):
    from datasets import load_dataset

    docs = []
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    ids = tok("\n".join(t for t in ds["text"] if t.strip()), add_special_tokens=False)["input_ids"]
    for i in range(args.wikitext):
        docs.append({"id": f"wikitext-{i}", "ids": ids[i * args.tokens:(i + 1) * args.tokens]})
    seen = set()
    for path in args.chains:
        for line in open(path):
            r = json.loads(line)
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            c = tok(r["text"], add_special_tokens=False)["input_ids"]
            if len(c) >= args.min_chain:
                docs.append({"id": f"chain-{r['id']}", "ids": c[: args.tokens]})
    return docs


def run(args):
    for kv in args.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tok = AutoTokenizer.from_pretrained(args.model)
    docs = documents(tok, args)
    kwargs = dict(max_model_len=args.tokens + 16, gpu_memory_utilization=0.85, seed=0, enable_prefix_caching=False,
                  max_num_batched_tokens=4096)
    kwargs.update(json.loads(args.llm))
    llm = LLM(args.model, **kwargs)
    outs = llm.generate([TokensPrompt(prompt_token_ids=d["ids"]) for d in docs],
                        SamplingParams(max_tokens=1, prompt_logprobs=0))
    res = {}
    for d, o in zip(docs, outs):
        lp = [o.prompt_logprobs[i][d["ids"][i]].logprob for i in range(1, len(d["ids"]))]
        res[d["id"]] = torch.tensor(lp, dtype=torch.float64)  # entry j: token j + 1 given tokens 0..j
    torch.save({"label": args.label, "env": args.env, "model": args.model, "logprobs": res},
               f"{os.environ['OUT']}/long_nll_{args.label}.pt")
    print(json.dumps({"label": args.label, "docs": len(docs),
                      "tokens": sum(len(v) for v in res.values()),
                      "nll": -sum(v.sum().item() for v in res.values()) / sum(len(v) for v in res.values())}))


def compare(labels):
    import torch

    runs = {lb: torch.load(f"{os.environ['OUT']}/long_nll_{lb}.pt")["logprobs"] for lb in labels}
    base = labels[0]
    ids = list(runs[base])
    out = {"labels": labels, "docs": len(ids), "groups": {}}
    for group in ("all", "wikitext", "chain"):
        gid = [i for i in ids if group == "all" or i.startswith(group)]
        if not gid:
            continue
        rows = []
        for lo, hi in zip(BUCKETS[:-1], BUCKETS[1:]):
            row = {"bucket": f"{lo}-{hi}"}
            n = 0
            for lb in labels:
                tot, cnt = 0.0, 0
                for i in gid:
                    x = runs[lb][i][lo:hi]
                    tot -= x.sum().item()
                    cnt += x.numel()
                if cnt == 0:
                    break
                row[f"nll_{lb}"] = tot / cnt
                n = cnt
            if n == 0:
                continue
            row["tokens"] = n
            for lb in labels[1:]:
                row[f"delta_{lb}"] = row[f"nll_{lb}"] - row[f"nll_{base}"]
            rows.append(row)
        total = {}
        for lb in labels:
            tot = -sum(runs[lb][i].sum().item() for i in gid)
            total[lb] = tot / sum(runs[lb][i].numel() for i in gid)
        out["groups"][group] = {"docs": len(gid), "nll": total,
                                "delta": {lb: total[lb] - total[base] for lb in labels[1:]}, "buckets": rows}
    print(json.dumps(out, indent=1))
    with open(f"{os.environ['OUT']}/long_nll_compare.json", "w") as f:
        json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--label")
    ap.add_argument("--tokens", type=int, default=32000)
    ap.add_argument("--wikitext", type=int, default=6)
    ap.add_argument("--chains", nargs="*", default=["/cache/refs/r1-distill-qwen-7b/eval_r1_bf16_aime24.jsonl",
                                                    "/cache/refs/r1-distill-qwen-7b/eval_r1_bf16_aime25.jsonl"])
    ap.add_argument("--min-chain", type=int, default=16384)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--llm", default="{}")
    ap.add_argument("--compare", nargs="+")
    args = ap.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        run(args)


if __name__ == "__main__":
    main()
