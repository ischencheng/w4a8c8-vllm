"""Attention-output error of the static-scale INT8 configurations on the real decode dumps of one model.

    python3 scripts/static_error_table.py --tag qwen3-8b

For every dumped layer (capture_kv.py writes the decode inputs and FA2's output) and every scales file
calibrate.py wrote (per-channel max, per-channel max + smooth-K, RoPE pair), the rel. L2 error against the
captured FA2 output of
  A      K/V quantized with the static scales and dequantized, bf16 attention (KV error alone)
  B_row  INT8 arithmetic with one q scale per (token, head)  (KVQ_CFG B_channel[_smooth])
  B_g32  INT8 arithmetic with one q scale per 32 channels    (KVQ_CFG B_channel[_smooth]_qgroup32)
P is quantized per 32 tokens, as the CUDA kernels do. Writes $OUT/static_error_<tag>.{json,md}.
"""
import argparse
import json
import os
from collections import defaultdict

import torch
from safetensors.torch import load_file

from kvq import scales
from kvq.capture import layer_index
from kvq.int8_ref import Cfg, paged_int8_attention
from kvq.ref_attn import compare

VARIANTS = {  # label: (scales file stem, smooth_k)
    "max": ("math_per_channel_max", False),
    "smooth": ("math_per_channel_max_smooth", True),
    "pair": ("math_per_channel_rope_pair", False),
}


def configs(smooth):
    return {"A": Cfg(impl="A", smooth_k=smooth),
            "B_row": Cfg(smooth_k=smooth, p_tile=32),
            "B_g32": Cfg(smooth_k=smooth, p_tile=32, q_gran="group32")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    by_layer = defaultdict(dict)
    for key, t in load_file(f"/cache/kv_capture/{args.tag}/decode_dumps.safetensors", device="cuda").items():
        layer, field = key.split("|")
        by_layer[layer][field] = t
    files = {lb: scales.load(f"/cache/scales/{args.tag}/{stem}.safetensors") for lb, (stem, _) in VARIANTS.items()}
    rows = []
    for layer in sorted(by_layer, key=layer_index):
        d = by_layer[layer]
        a = (d["q"], d["k_cache"], d["v_cache"], d["cu_seqlens_q"], d["seq_lens"], d["block_table"],
             d["softmax_scale"].item())
        row = {"layer": layer_index(layer)}
        for lb, (_, smooth) in VARIANTS.items():
            st = scales.for_layer(files[lb], layer, 0, 1, "cuda")
            for name, cfg in configs(smooth).items():
                row[f"{lb}_{name}"] = compare(d["output"], paged_int8_attention(cfg, st)(*a))["rel_l2"]
        rows.append(row)
        print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    names = [k for k in rows[0] if k != "layer"]
    mean = {n: sum(r[n] for r in rows) / len(rows) for n in names}
    worst = {n: max(r[n] for r in rows) for n in names}
    lines = ["| layer | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines += [f"| {r['layer']} | " + " | ".join(f"{100 * r[n]:.2f}%" for n in names) + " |" for r in rows]
    lines.append("| **mean** | " + " | ".join(f"**{100 * mean[n]:.2f}%**" for n in names) + " |")
    lines.append("| worst | " + " | ".join(f"{100 * worst[n]:.2f}%" for n in names) + " |")
    out = os.environ["OUT"]
    with open(f"{out}/static_error_{args.tag}.md", "w") as f:
        f.write(f"attention output rel_l2 vs captured FA2 output, static scales ({args.tag})\n\n" + "\n".join(lines) + "\n")
    with open(f"{out}/static_error_{args.tag}.json", "w") as f:
        json.dump({"rows": rows, "mean": mean, "worst": worst}, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
