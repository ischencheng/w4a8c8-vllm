"""Does the integrated RoPE-pair variant reproduce the file eval_long_kv.py wrote (and evaluated)?

    python3 scripts/check_pair_repro.py --tag qwen2.5-7b --model Qwen/Qwen2.5-7B-Instruct [--other-tag T]

1. Re-derive <calib>_per_channel_rope_pair from the saved merged stats (<calib>.stats.pt) with
   kvq.scales.from_stats_rope_pair and the layout kvq.rope reads from the config, and compare it
   tensor by tensor (bit equality) with /cache/scales/<tag>/<calib>_per_channel_rope_pair.safetensors.
2. With --other-tag: compare that file with the one a fresh calibrate.py run wrote under another tag
   (same model, same calibration set), to see whether calibration itself repeats bit for bit.
"""
import argparse
import json
import os

import torch
from transformers import AutoConfig

from kvq import rope, scales


def compare(a, b):
    out = {"layers": len(a), "same_layers": a.keys() == b.keys(), "bit_equal_tensors": 0, "tensors": 0,
           "max_rel_diff": 0.0}
    for name in a:
        for k in a[name]:
            x, y = a[name][k], b[name][k]
            out["tensors"] += 1
            out["bit_equal_tensors"] += int(torch.equal(x, y))
            out["max_rel_diff"] = max(out["max_rel_diff"], ((x - y).abs() / y.abs().clamp(min=1e-12)).max().item())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", default="math")
    ap.add_argument("--other-tag", default=None)
    args = ap.parse_args()
    root = f"/cache/scales/{args.tag}"
    layout = rope.layout_from_config(AutoConfig.from_pretrained(args.model))
    stats = torch.load(f"{root}/{args.calib}.stats.pt")["stats"]
    derived = {n: scales.from_stats_rope_pair(st, layout["rotary_dim"], layout["style"]) for n, st in stats.items()}
    evaluated = scales.load(f"{root}/{args.calib}_per_channel_rope_pair.safetensors")
    res = {"tag": args.tag, "layout": layout, "rederived_vs_file": compare(derived, evaluated)}
    if args.other_tag:
        other = scales.load(f"/cache/scales/{args.other_tag}/{args.calib}_per_channel_rope_pair.safetensors")
        res["recalibrated_vs_file"] = compare(other, evaluated)
        smooth_a = scales.load(f"{root}/{args.calib}_per_channel_max_smooth.safetensors")
        smooth_b = scales.load(f"/cache/scales/{args.other_tag}/{args.calib}_per_channel_max_smooth.safetensors")
        res["recalibrated_smooth_vs_file"] = compare(smooth_b, smooth_a)
    print(json.dumps(res, indent=1))
    with open(f"{os.environ['OUT']}/pair_repro_{args.tag}.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
