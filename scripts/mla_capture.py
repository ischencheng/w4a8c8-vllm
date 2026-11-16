"""MLA: capture latent-cache statistics on DeepSeek-V2-Lite and write static scales.

    python3 scripts/mla_capture.py [--calib math|text] [--tp N] [--pp N] [--dp N [--ep]]

Calibration prompts are GSM8K train answered by the model (math; the decode tokens depend on the
parallel layout's numerics) or Wikipedia text, prefill only (text; the same tokens under every layout,
so it isolates the merge from data drift). Evaluation uses GSM8K test.

Every rank records only what it writes into its own latent cache: under TP the whole latent (MLA has
one kv "head", computed with replicated weights on every rank), under PP its stage's layers, under DP
its share of the prompts. scales.merge_mla_ranks keeps one copy of the TP replicas (and reports how far
they are apart), unites the stages and combines the DP replicas.

Files under /cache/mla/dsv2-lite/: capture<sfx>.pt (merged stats and sampled rows), ranks<sfx>.pt (each
rank's stats), scales<sfx>.safetensors (plain) and scales<sfx>_smooth.safetensors, where <sfx> is empty for
the single-GPU math run (the files ext_mla.sh uses) and e.g. "_text_tp2" otherwise. The single-GPU run
also keeps one decode dump per DUMP_LAYERS layer for mla_analyze.py.
"""
import argparse
import json
import os
import random

os.environ["KVQ_MLA"] = "capture"

import torch
from datasets import load_dataset
from safetensors.torch import save_file
from vllm import LLM, SamplingParams

from kvq import data, dp, mla, scales

ROOT = "/cache/mla/dsv2-lite"
RANK_KEYS = ("tp_rank", "tp_size", "pp_rank", "pp_size", "dp_rank", "dp_size")


def calib_prompts(kind, n):
    if kind == "math":  # as the first (single-GPU) MLA calibration
        ds = load_dataset("openai/gsm8k", "main", split="train")
        rows = random.Random(1).sample(list(ds), n)
        return [data.math_messages(r["question"]) for r in rows], 1024
    # as scripts/calibrate.py --calib text: raw Wikipedia text, prefill only
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n".join(t for t in ds["text"] if t.strip())
    chunks = [text[i:i + 6000] for i in range(0, len(text), 6000)]
    rows = random.Random(1).sample(chunks, n)
    return [[{"role": "user", "content": f"Summarize:\n{c}"}] for c in rows], 1


def engine_records(dp_rank, dp_size, args):
    """One engine (one DP rank) runs its share of the prompts; returns the records of its TP x PP ranks."""
    msgs, max_tokens = calib_prompts(args.calib, args.n)
    msgs = dp.shard(msgs, dp_rank, dp_size)
    if args.tp == args.pp == dp_size == 1:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # no IPC for the sampled rows
    llm = LLM(args.model, enforce_eager=True, max_model_len=4096, gpu_memory_utilization=0.85, seed=0,
              trust_remote_code=True, attention_config={"backend": "TRITON_MLA"},
              tensor_parallel_size=args.tp, pipeline_parallel_size=args.pp, enable_expert_parallel=args.ep,
              **({"max_num_seqs": args.max_num_seqs} if args.max_num_seqs else {}),
              **({"max_num_batched_tokens": args.max_num_batched_tokens} if args.max_num_batched_tokens else {}))
    llm.chat(msgs, SamplingParams(temperature=0, max_tokens=max_tokens))
    # The replica index comes from here, as in calibrate.py.
    return [{**r, "dp_rank": dp_rank, "dp_size": dp_size} for r in llm.collective_rpc(mla.collect)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V2-Lite-Chat")
    ap.add_argument("--calib", default="math", choices=["math", "text"])
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--pp", type=int, default=1)
    ap.add_argument("--dp", type=int, default=1, help="offline data parallel engines (kvq/dp.py)")
    ap.add_argument("--ep", action="store_true", help="expert parallelism (DeepSeek-V2-Lite is MoE)")
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="change only the batch composition (one GPU), to size its numerical effect")
    ap.add_argument("--max-num-batched-tokens", type=int, default=None, help="as --max-num-seqs")
    args = ap.parse_args()
    if args.tp * args.pp * args.dp > 1:
        os.environ["KVQ_DUMP_LAYERS"] = ""  # workers start after this: no per-rank decode dumps over IPC

    if args.dp > 1:
        records = [r for rank in dp.run(engine_records, args.dp, args, coordinated=True,
                                        gpus_per_rank=args.tp * args.pp) for r in rank]
    else:
        records = engine_records(0, 1, args)
    stats, samples, report = scales.merge_mla_ranks(records)

    par = "".join(f"_{k}{v}" for k, v in (("tp", args.tp), ("pp", args.pp), ("dp", args.dp)) if v > 1)
    par += ("_ep" if args.ep else "") + (f"_seqs{args.max_num_seqs}" if args.max_num_seqs else "")
    par += f"_mnbt{args.max_num_batched_tokens}" if args.max_num_batched_tokens else ""
    sfx = "" if args.calib == "math" and not par else f"_{args.calib}{par}"
    out_dir = f"{os.environ['OUT']}/scales"
    os.makedirs(ROOT, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    torch.save({"stats": stats, "samples": samples}, f"{ROOT}/capture{sfx}.pt")
    torch.save({"ranks": [{**{k: r[k] for k in RANK_KEYS if k in r}, "stats": r["stats"]} for r in records]},
               f"{ROOT}/ranks{sfx}.pt")
    dumps = records[0]["dumps"] if len(records) == 1 else {}  # a TP rank's dump has only its q heads
    flat = {f"{i}|{k}": v.contiguous() for i, d in dumps.items() for k, v in d.items()}
    if flat:
        save_file(flat, f"{ROOT}/decode_dumps.safetensors")
    for smooth in (False, True):
        name = f"scales{sfx}{'_smooth' if smooth else ''}.safetensors"
        st = mla.static_scales(stats, smooth)
        save_file(st, f"{ROOT}/{name}")
        save_file(st, f"{out_dir}/{name}")
        # the same with one k_pe absmax per RoPE pair (for KVQ_MLA_ROPE=1; see scripts/mla_long.py)
        pair = name.replace(".safetensors", "_kpe_pair.safetensors")
        save_file(mla.with_rope_pair_scales(st), f"{ROOT}/{pair}")
        save_file(mla.with_rope_pair_scales(st), f"{out_dir}/{pair}")
    summary = {"suffix": sfx, "layers": len(stats), "tokens": stats[min(stats)]["c"]["tokens"],
               "dumps": sorted(dumps), "merge": report,
               "ranks": [{k: r[k] for k in RANK_KEYS if k in r} | {
                   "layers": sorted(r["stats"]),
                   "tokens": r["stats"][min(r["stats"])]["c"]["tokens"] if r["stats"] else 0} for r in records]}
    print(json.dumps(summary, indent=1))
    with open(f"{os.environ['OUT']}/mla_capture{sfx}.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
