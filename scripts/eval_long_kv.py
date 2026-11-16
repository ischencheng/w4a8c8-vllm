"""Static scales along one long sequence: how much of K / V falls outside the int8 range, by position.

    python3 scripts/eval_long_kv.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --tag r1-distill-qwen-7b

The math calibration answers 512 short GSM8K questions, so every K row it sees sits at a position
below ~1k. RoPE rotates each channel pair (i, i + D/2) by an angle that grows with the position; a
pair whose low frequency barely moves within 1k tokens turns a long way by 20k, and a channel that
was small at short positions (and got a small static scale) can then be large. This script prefills
one long document in bf16 with capture on, which keeps every K / V row in position order, and
quantizes the rows with each scales variant. Per position bucket it reports the fraction of elements
outside +-127.5 steps (clipped) and the relative error |deq(q(x)) - x| / |x|, over all layers.

Variants: the files calibrate.py wrote (/cache/scales/<tag>/<calib>_per_channel_max[_smooth]), plus two
written here, both without smooth-K:
  * rope_pair: each channel takes the bound sqrt(m_i^2 + m_j^2) of its RoPE pair (i, j = i +- D/2) from the
    short calibration's |K| max m. A rotation keeps the pair's norm, so this bounds K at every position
    for the same pre-RoPE values. V has no RoPE and keeps its per-channel max.
  * long: per-channel max of the short calibration and this document together.
"""
import argparse
import json
import os

os.environ["KVQ_CAPTURE"] = "1"
os.environ["KVQ_CAPTURE_MAX_TOKENS"] = str(10**9)   # keep every row, in order
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # capture lives in this process

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from kvq import capture, quant, scales

BUCKETS = [0, 512, 1024, 2048, 4096, 8192, 16384, 24576, 32768]


def rope_pair(absmax):
    d = absmax.shape[-1] // 2
    m2 = absmax.float() ** 2
    pair = (m2[..., :d] + m2[..., d:]).sqrt()
    return torch.cat([pair, pair], -1)


def document(tok, n, path=None):
    if path:  # a jsonl of model answers (run_eval output): concatenate the texts
        text = "\n\n".join(json.loads(line)["text"] for line in open(path))
    else:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        text = "\n".join(t for t in ds["text"] if t.strip())
    ids = tok(text, add_special_tokens=False)["input_ids"]
    assert len(ids) >= n, f"document has only {len(ids)} tokens"
    return ids[:n]


def bucket_stats(x, scale, mu):
    """x: (T, H, D) rows in position order; returns per-bucket clip fraction and relative error."""
    if mu is not None:
        x = x - mu
    r = x / scale
    clipped = (r.abs() > quant.QMAX + 0.5)
    deq = torch.clamp(torch.round(r), -quant.QMAX, quant.QMAX) * scale
    err = (deq - x).flatten(1).norm(dim=1) ** 2
    ref = x.flatten(1).norm(dim=1) ** 2
    out = []
    for lo, hi in zip(BUCKETS[:-1], BUCKETS[1:]):
        if lo >= x.shape[0]:
            break
        s = slice(lo, min(hi, x.shape[0]))
        out.append({"bucket": f"{lo}-{hi}", "clip_frac": clipped[s].float().mean().item(),
                    "rel_err": (err[s].sum() / ref[s].sum()).sqrt().item()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--tag", default="r1-distill-qwen-7b")
    ap.add_argument("--calib", default="math")
    ap.add_argument("--tokens", type=int, default=32000)
    ap.add_argument("--text-jsonl", default=None, help="model answers to use as the document instead of wikitext")
    ap.add_argument("--label", default="wikitext")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = document(tok, args.tokens, args.text_jsonl)
    llm = LLM(args.model, enforce_eager=True, max_model_len=args.tokens + 16, gpu_memory_utilization=0.85,
              enable_prefix_caching=False, max_num_batched_tokens=8192, seed=0)
    llm.generate([TokensPrompt(prompt_token_ids=ids)], SamplingParams(max_tokens=1))
    rec = llm.collective_rpc(capture.collect)[0]

    root = f"/cache/scales/{args.tag}"
    short = torch.load(f"{root}/{args.calib}.stats.pt")["stats"]
    variants = {v: scales.load(f"{root}/{args.calib}_per_channel_{v}.safetensors") for v in ("max", "max_smooth")}
    variants["rope_pair"] = {n: {"k_scale": quant.scale_from_absmax(rope_pair(st["k_absmax"])),
                                 "v_scale": quant.scale_from_absmax(st["v_absmax"].float())} for n, st in short.items()}
    long_st = rec["stats"]
    variants["long"] = {n: {"k_scale": quant.scale_from_absmax(torch.maximum(st["k_absmax"], long_st[n]["k_absmax"]).float()),
                            "v_scale": quant.scale_from_absmax(torch.maximum(st["v_absmax"], long_st[n]["v_absmax"]).float())}
                        for n, st in short.items()}
    for v in ("rope_pair", "long"):
        scales.save(f"{root}/{args.calib}_per_channel_{v}.safetensors", variants[v])

    res = {"model": args.model, "document": args.text_jsonl or "wikitext-103 test", "tokens": len(ids),
           "variants": {}}
    for vname, sc in variants.items():
        per_side = {"k": [], "v": []}
        for name, smp in rec["samples"].items():
            for side in ("k", "v"):
                x = smp[side].float()[: len(ids)]
                s = sc[name][f"{side}_scale"].float()
                mu = sc[name].get("k_mu") if side == "k" else None
                per_side[side].append(bucket_stats(x, s, None if mu is None else mu.float()))
        summary = {}
        for side, layers in per_side.items():
            rows = []
            for b in range(len(layers[0])):
                cf = [layer[b]["clip_frac"] for layer in layers]
                re_ = [layer[b]["rel_err"] for layer in layers]
                rows.append({"bucket": layers[0][b]["bucket"], "clip_frac_mean": sum(cf) / len(cf),
                             "clip_frac_max": max(cf), "rel_err_mean": sum(re_) / len(re_), "rel_err_max": max(re_)})
            summary[side] = rows
        res["variants"][vname] = summary
    print(json.dumps(res, indent=1))
    with open(f"{os.environ['OUT']}/long_kv_{args.label}.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
