"""How much does the last-bit difference between two RoPE-pair scale files change the int8 cache?

    python3 scripts/check_pair_flips.py --model Qwen/Qwen2.5-7B-Instruct --tag qwen2.5-7b

The file eval_long_kv.py wrote (float32 derivation, evaluated) and the one kvq.scales now derives from
the same stats (float64, then one rounding) differ by at most one float32 ulp in some K scales. This
prefills one long wikitext-103 document in bf16 with capture on and quantizes every K row the model
wrote with both: the count of int8 values that differ is the whole effect on the cache.
"""
import argparse
import json
import os

os.environ["KVQ_CAPTURE"] = "1"
os.environ["KVQ_CAPTURE_MAX_TOKENS"] = str(10**9)
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from kvq import capture, quant, rope, scales


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--tag", default="qwen2.5-7b")
    ap.add_argument("--tokens", type=int, default=32000)
    args = ap.parse_args()
    from datasets import load_dataset

    tok = AutoTokenizer.from_pretrained(args.model)
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    ids = tok("\n".join(t for t in ds["text"] if t.strip()), add_special_tokens=False)["input_ids"][: args.tokens]
    llm = LLM(args.model, enforce_eager=True, max_model_len=args.tokens + 16, gpu_memory_utilization=0.85,
              enable_prefix_caching=False, max_num_batched_tokens=8192, seed=0)
    llm.generate([TokensPrompt(prompt_token_ids=ids)], SamplingParams(max_tokens=1))
    rec = llm.collective_rpc(capture.collect)[0]
    root = f"/cache/scales/{args.tag}"
    layout = rope.layout_from_config(AutoConfig.from_pretrained(args.model))
    stats = torch.load(f"{root}/math.stats.pt", map_location="cpu")["stats"]
    old = scales.load(f"{root}/math_per_channel_rope_pair.safetensors")
    new = {n: scales.from_stats_rope_pair(st, layout["rotary_dim"], layout["style"]) for n, st in stats.items()}
    res = {"model": args.model, "tokens": len(ids), "k_scale_elements_differing": 0, "k_scale_elements": 0,
           "max_rel_scale_diff": 0.0, "k_elements": 0, "k_int8_differing": 0, "v_int8_differing": 0}
    for name, smp in rec["samples"].items():
        a, b = old[name]["k_scale"].float(), new[name]["k_scale"].float()
        res["k_scale_elements"] += a.numel()
        res["k_scale_elements_differing"] += int((a != b).sum())
        res["max_rel_scale_diff"] = max(res["max_rel_scale_diff"], ((a - b).abs() / b).max().item())
        k = smp["k"].float()[: len(ids)]
        res["k_elements"] += k.numel()
        res["k_int8_differing"] += int((quant.quantize(k, a) != quant.quantize(k, b)).sum())
        v = smp["v"].float()[: len(ids)]
        res["v_int8_differing"] += int((quant.quantize(v, old[name]["v_scale"].float())
                                       != quant.quantize(v, new[name]["v_scale"].float())).sum())
    print(json.dumps(res, indent=1))
    with open(f"{os.environ['OUT']}/pair_flips_{args.tag}.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
