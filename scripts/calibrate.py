"""Stage 6 / extension 3.5(a): collect KV statistics on a calibration set and write static scales.

    python3 scripts/calibrate.py --calib math [--tp N] [--pp N] [--dp N [--ep]]
writes /cache/scales/<tag>/<calib>[_tpN][_ppN][_dpN][_ep].stats.pt (merged stats, plus the stats each
rank recorded in .ranks.pt) and one scales file per (granularity, method, smooth) variant under
/cache/scales/<tag>/ and $OUT/scales/, plus <calib>..._per_channel_rope_pair.safetensors, the default:
K scales that hold at every RoPE position (scales.from_stats_rope_pair; the pairing comes from the HF
config via kvq.rope and is checked against the loaded model's RotaryEmbedding). Every rank records only what it writes into its own KV cache
(its kv heads, its pipeline stage's layers, its DP share of the prompts); scales.merge_ranks combines.
Calibration never uses the evaluation splits (GSM8K test, AIME24).
"""
import argparse
import json
import os
import random

os.environ["KVQ_CAPTURE"] = "1"
os.environ.setdefault("KVQ_CAPTURE_MAX_TOKENS", "8192")

import torch
from datasets import load_dataset
from transformers import AutoConfig
from vllm import LLM, SamplingParams

from kvq import capture, data, dp, rope, scales

VARIANTS = [  # (granularity, method, smooth_k)
    ("per_channel", "max", False), ("per_channel", "max", True), ("per_channel", "q0.999", True),
    ("per_channel", "q0.9999", True), ("per_head", "max", False), ("per_head", "max", True),
]


def calib_prompts(kind, n):
    if kind == "math":   # GSM8K train questions, answered by the model (prefill + decode KV)
        ds = load_dataset("openai/gsm8k", "main", split="train")
        rows = random.Random(1).sample(list(ds), n)
        return [data.math_messages(r["question"]) for r in rows], 512
    if kind == "aime":   # past AIME problems (2015-2023: none of the AIME24 / AIME25 we evaluate), answered by the
        # model; run with KVQ_THINKING=1 for long reasoning chains (the project 4 docs calibrate on AIME)
        ds = load_dataset("gneubig/aime-1983-2024", split="train")
        rows = [r for r in ds if 2015 <= r["Year"] <= 2023]
        rows = random.Random(1).sample(rows, min(n, len(rows)))
        return [data.math_messages(r["Question"]) for r in rows], 3584
    if kind == "chat":   # general chat (UltraChat train_sft first user turns, the project 5 docs' calibration set)
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
        idx = random.Random(1).sample(range(len(ds)), n)
        return [[{"role": "user", "content": ds[i]["messages"][0]["content"][:6000]}] for i in idx], 512
    if kind == "text":   # raw Wikipedia text, prefill only
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        text = "\n".join(t for t in ds["text"] if t.strip())
        chunks = [text[i:i + 6000] for i in range(0, len(text), 6000)]
        rows = random.Random(1).sample(chunks, n)
        return [[{"role": "user", "content": f"Summarize:\n{c}"}] for c in rows], 1
    raise ValueError(kind)


def engine_records(dp_rank, dp_size, args):
    """One engine (one DP rank) runs its share of the calibration prompts; returns the records of its
    TP x PP ranks."""
    msgs, max_tokens = calib_prompts(args.calib, args.n)
    msgs = dp.shard(msgs, dp_rank, dp_size)
    if args.tp == args.pp == dp_size == 1:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # no IPC for the sampled rows
    llm = LLM(args.model, enforce_eager=True, max_model_len=4096, gpu_memory_utilization=0.85, seed=0,
              tensor_parallel_size=args.tp, pipeline_parallel_size=args.pp, enable_expert_parallel=args.ep,
              **json.loads(args.llm))
    llm.chat(msgs, SamplingParams(temperature=0, max_tokens=max_tokens), chat_template_kwargs=data.chat_kwargs())
    # The replica index comes from here: independent engines (dense DP) all see DP rank 0 in vLLM.
    rope_rt = llm.collective_rpc(rope.runtime_layout)[0]  # what vLLM rotates, to check the config-derived pairing
    return [{**r, "dp_rank": dp_rank, "dp_size": dp_size, "rope": rope_rt} for r in llm.collective_rpc(capture.collect)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--tag", default="qwen2.5-7b")
    ap.add_argument("--calib", default="math", choices=["math", "aime", "chat", "text"])
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--pp", type=int, default=1)
    ap.add_argument("--dp", type=int, default=1, help="offline data parallel engines (kvq/dp.py)")
    ap.add_argument("--ep", action="store_true", help="expert parallelism for MoE models")
    ap.add_argument("--llm", default="{}", help="extra LLM(...) kwargs as JSON, e.g. a quantized model's "
                    '\'{"linear_backend": "humming"}\' so calibration sees the served kernel path')
    args = ap.parse_args()

    if args.dp > 1:
        # EP needs vLLM's DP group (MoE all-to-all); dense models run independent engines
        records = [r for rank in dp.run(engine_records, args.dp, args, coordinated=args.ep,
                                        gpus_per_rank=args.tp * args.pp) for r in rank]
    else:
        records = engine_records(0, 1, args)
    num_kv_heads = AutoConfig.from_pretrained(args.model).num_key_value_heads
    stats, samples = scales.merge_ranks(records, num_kv_heads)

    suffix = args.calib + "".join(f"_{k}{v}" for k, v in (("tp", args.tp), ("pp", args.pp), ("dp", args.dp))
                                  if v > 1) + ("_ep" if args.ep else "")
    root = f"/cache/scales/{args.tag}"
    out_dir = f"{os.environ['OUT']}/scales"
    os.makedirs(root, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    torch.save({"stats": stats}, f"{root}/{suffix}.stats.pt")
    rank_keys = ("tp_rank", "tp_size", "pp_rank", "pp_size", "dp_rank", "dp_size")
    torch.save({"ranks": [{**{k: r[k] for k in rank_keys if k in r}, "stats": r["stats"]} for r in records]},
               f"{root}/{suffix}.ranks.pt")
    summary = {"tokens": next(iter(stats.values()))["tokens"], "layers": len(stats), "variants": [],
               "ranks": [{k: r[k] for k in rank_keys if k in r} | {"layers": len(r["stats"]),
                         "tokens": next(iter(r["stats"].values()))["tokens"] if r["stats"] else 0}
                         for r in records]}
    for gran, method, smooth in VARIANTS:
        layer_scales = {name: scales.from_stats(stats[name], samples[name], gran, method, smooth) for name in stats}
        fname = f"{suffix}_{gran}_{method}{'_smooth' if smooth else ''}.safetensors"
        scales.save(f"{root}/{fname}", layer_scales)
        scales.save(f"{out_dir}/{fname}", layer_scales)
        summary["variants"].append(fname)
    # RoPE-pair K scales (the default since the long-context check, docs/ext/evals.md).
    layout = rope.layout_from_config(AutoConfig.from_pretrained(args.model))
    runtime = next((r["rope"] for r in records if r.get("rope")), None)
    summary["rope"] = {"config": layout, "runtime": runtime}
    head_dim = next(iter(stats.values()))["k_absmax"].shape[-1]
    if layout is None:
        print("no per-head RoPE pairing (MLA latent): rope_pair not written")
    elif layout["head_dim"] != head_dim or (runtime is not None and any(
            runtime[k] != layout[k] for k in ("style", "rotary_dim", "head_dim"))):
        print(f"WARNING: RoPE layout from the config {layout} disagrees with the model ({runtime}, "
              f"K head_dim {head_dim}): rope_pair not written")
    else:
        layer_scales = {name: scales.from_stats_rope_pair(stats[name], layout["rotary_dim"], layout["style"])
                        for name in stats}
        fname = f"{suffix}_per_channel_rope_pair.safetensors"
        scales.save(f"{root}/{fname}", layer_scales)
        scales.save(f"{out_dir}/{fname}", layer_scales)
        summary["variants"].append(fname)
    print(json.dumps(summary, indent=1))
    with open(f"{os.environ['OUT']}/calib_{suffix}.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
