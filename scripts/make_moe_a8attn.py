"""Config-only variant of a pack-quantized W4 MoE checkpoint whose attention projections are declared W4A8
(dynamic per-token symmetric INT8 activations); the experts keep the W4A16 declaration.

    python3 scripts/make_moe_a8attn.py --src /wq/ckpt/moe_w4ch --dst /cache/ckpt/moe_w4ch_a8attn

Why (vLLM 0.33, read at the v0.33.0 tag):
- The attention projections of a WNA16 checkpoint run `CompressedTensorsWNA16` on Humming with input quantization
  `Disabled`: VLLM_HUMMING_INPUT_QUANT_CONFIG is read only by the MoE path (utils/humming/moe.py), and a Humming
  linear layer gets an input format only from `layer._humming_input_quant_config`, which only the WNA8Int / WNA4Int
  schemes set, i.e. when the checkpoint declares input_activations.
- Declared W4A8 (int, symmetric, dynamic, per token) on pack-quantized weights selects `CompressedTensorsWNA8Int`
  (`_is_wNaM_int`). The Humming linear path allows the input-schema fallback and drops 8-bit inputs on groupwise
  weights ("prefer wna16 for groupwise"), so this is done for channelwise weights only.
- The experts cannot be declared W4A8: compressed-tensors' W4A8-int MoE method is CPU only. They stay WNA16 and get
  INT8 inputs on Humming from VLLM_HUMMING_INPUT_QUANT_CONFIG.

The weights are not touched: every file except config.json is a symlink to --src (read-only Volume), and config.json
gets a second config group whose regex target matches the attention projections; the first matching target wins in
vLLM's find_matched_target, and a layer name is checked before the "Linear" class-name target.
"""
import argparse
import json
import shutil
from pathlib import Path

A8 = {"dynamic": True, "group_size": None, "num_bits": 8, "strategy": "token", "symmetric": True, "type": "int"}
ATTN = r"re:.*self_attn\.(q|k|v|o|qkv)_proj$"


def variant_config(cfg: dict) -> dict:
    q = cfg["quantization_config"]
    if q.get("format") != "pack-quantized" or len(q["config_groups"]) != 1:
        raise SystemExit("needs a pack-quantized checkpoint with one config group")
    (name, g), = q["config_groups"].items()
    w = g["weights"]
    if not (w["num_bits"] == 4 and w["type"] == "int" and w["symmetric"] and w["strategy"] == "channel"):
        raise SystemExit(f"needs symmetric channelwise int4 weights (Humming drops A8 on groupwise), got {w}")
    if g.get("input_activations"):
        raise SystemExit(f"{name} already has input activations")
    attn = dict(g, targets=[ATTN], input_activations=A8)
    new_q = dict(q, config_groups={"attn_w4a8": attn, name: g})  # the attention group first
    return dict(cfg, quantization_config=new_q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    a = ap.parse_args()
    cfg = variant_config(json.loads((a.src / "config.json").read_text()))
    if a.dst.exists():
        shutil.rmtree(a.dst)
    a.dst.mkdir(parents=True)
    linked = 0
    for f in sorted(a.src.iterdir()):
        if f.is_file() and f.name not in ("config.json", "DONE"):
            (a.dst / f.name).symlink_to(f.resolve())
            linked += 1
    (a.dst / "config.json").write_text(json.dumps(cfg, indent=2))
    meta = {"src": str(a.src), "linked_files": linked, "attn_target": ATTN, "attn_input_activations": A8}
    (a.dst / "variant.json").write_text(json.dumps(meta, indent=1))
    (a.dst / "DONE").write_text("")
    print("[a8attn] " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
