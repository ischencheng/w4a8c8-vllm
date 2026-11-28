"""QDA's `rotate` (R1 on the residual stream, R2 on the value heads) applied shard by shard to a Qwen3 / Qwen3-MoE
safetensors checkpoint, for a model whose BF16 weights do not fit in one container's host memory.

    python rotate_stream.py --src <hf snapshot dir> --dst <out dir> [--device cuda]

Why: QDA's rotate is a model step, so a build that has it keeps the whole model in host memory (`residency: stream`;
`disk` is refused with "model steps ['rotate'] need the whole model"). Qwen3-235B-A22B is 437.9 GiB in BF16 and the
container gets at most 336 GiB. Every product of the rotation touches one tensor, given the norm gains, so it can run
one shard at a time; the QDA build then gets the rotated checkpoint and only layer steps (`gptq`), which `disk` runs.

Same rotation as qda_quant/steps/rotate.py (read at the QDA pin of .agents/quant-lab): Q = orthogonal(hidden, seed),
R = orthogonal(head_dim, seed + 1), both from QDA's own `orthogonal`; products in fp64 and a round to the stored dtype
after each of QDA's in-place steps, in QDA's order:
- readers of a norm (q/k/v_proj after input_layernorm; the router mlp.gate and every expert's gate/up_proj after
  post_attention_layernorm; lm_head after model.norm): fold the gain into the input columns, round, then W Q, round;
  the norm becomes ones (Qwen3's RMSNorm is x * w, QDA's offset 0)
- writers (o_proj, every expert's down_proj): Q^T W, round
- embed_tokens: E Q, round
- R2, after R1: v_proj rows per KV head R^T W_h, round; o_proj columns per query head W_h R, round
- q_norm / k_norm act after q/k_proj's output and are left as they are
Any other tensor name stops the script, so an architecture with more (shared experts, biases, MTP) is not half rotated.
"""
import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
NORMS = ("input_layernorm.weight", "post_attention_layernorm.weight")
ATTN_READERS = {f"self_attn.{p}_proj.weight" for p in "qkv"}
EXPERT_READ = re.compile(r"^mlp\.experts\.\d+\.(gate|up)_proj\.weight$")
EXPERT_WRITE = re.compile(r"^mlp\.experts\.\d+\.down_proj\.weight$")
DENSE_READ = {"mlp.gate_proj.weight", "mlp.up_proj.weight"}  # dense Qwen3 layers (the 8B test case)
UNCHANGED = {"self_attn.q_norm.weight", "self_attn.k_norm.weight"}


def orthogonal(d: int, seed: int) -> torch.Tensor:
    from qda_quant.steps.rotate import orthogonal as qda_orthogonal
    return qda_orthogonal(d, seed)


def fold(p: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    return (p.double() * gain.double()[None, :]).to(p.dtype)


def right(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (p.double() @ q).to(p.dtype)


def left(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (q.T @ p.double()).to(p.dtype)


def r2_v(p: torch.Tensor, r: torch.Tensor, hd: int) -> torch.Tensor:
    wv = p.double().reshape(-1, hd, p.shape[-1])
    return torch.einsum("ij,kjd->kid", r.T, wv).reshape(p.shape).to(p.dtype)


def r2_o(p: torch.Tensor, r: torch.Tensor, hd: int) -> torch.Tensor:
    wo = p.double().reshape(p.shape[0], -1, hd)
    return (wo @ r).reshape(p.shape).to(p.dtype)


def gains(src: Path, weight_map: dict) -> dict:
    names = [k for k in weight_map if k == "model.norm.weight" or k.endswith(NORMS)]
    out = {}
    for f in sorted({weight_map[k] for k in names}):
        with safe_open(src / f, "pt") as h:
            for k in names:
                if weight_map[k] == f:
                    out[k] = h.get_tensor(k)
    return out


def rotate_tensor(name: str, t: torch.Tensor, g: dict, q, r, hd: int, dev) -> tuple[torch.Tensor, str]:
    """The rotated tensor and its kind, for the counts."""
    if name.endswith(".bias"):
        raise SystemExit(f"{name}: biases are not handled")
    x = t.to(dev)
    if name == "model.embed_tokens.weight":
        return right(x, q), "embed"
    if name == "lm_head.weight":
        return right(fold(x, g["model.norm.weight"].to(dev)), q), "lm_head"
    if name == "model.norm.weight":
        return torch.ones_like(x), "norm"
    m = LAYER.match(name)
    if not m:
        raise SystemExit(f"{name}: not a tensor this rotation knows")
    i, rest = m.group(1), m.group(2)
    attn_gain = lambda: g[f"model.layers.{i}.input_layernorm.weight"].to(dev)  # noqa: E731
    mlp_gain = lambda: g[f"model.layers.{i}.post_attention_layernorm.weight"].to(dev)  # noqa: E731
    if rest in NORMS:
        return torch.ones_like(x), "norm"
    if rest in UNCHANGED:
        return x, "qk_norm"
    if rest in ATTN_READERS:
        y = right(fold(x, attn_gain()), q)
        if rest == "self_attn.v_proj.weight":
            return r2_v(y, r, hd), "v_proj"
        return y, "qk_proj"
    if rest == "self_attn.o_proj.weight":
        return r2_o(left(x, q), r, hd), "o_proj"
    if rest == "mlp.gate.weight":
        return right(fold(x, mlp_gain()), q), "router"
    if EXPERT_READ.match(rest) or rest in DENSE_READ:
        return right(fold(x, mlp_gain()), q), "mlp_in"
    if EXPERT_WRITE.match(rest) or rest == "mlp.down_proj.weight":
        return left(x, q), "mlp_out"
    raise SystemExit(f"{name}: not a tensor this rotation knows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0, help="QDA rotate's seed (its default 0); R2 uses seed + 1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = json.loads((a.src / "config.json").read_text())
    if cfg["model_type"] not in ("qwen3", "qwen3_moe"):
        raise SystemExit(f"model_type {cfg['model_type']}: only qwen3 / qwen3_moe are handled")
    if cfg.get("tie_word_embeddings"):
        raise SystemExit("tied embeddings: lm_head and embed_tokens would need one tensor rotated two ways")
    if cfg.get("attention_bias"):
        raise SystemExit("attention biases are not handled")
    d = cfg["hidden_size"]
    hd = cfg.get("head_dim") or d // cfg["num_attention_heads"]
    dev = torch.device(a.device)
    q = orthogonal(d, a.seed).to(dev)
    r = orthogonal(hd, a.seed + 1).to(dev)
    idx_path = a.src / "model.safetensors.index.json"
    weight_map = json.loads(idx_path.read_text())["weight_map"] if idx_path.exists() else None
    shards = sorted(set(weight_map.values())) if weight_map else ["model.safetensors"]
    if weight_map is None:
        with safe_open(a.src / shards[0], "pt") as h:
            weight_map = {k: shards[0] for k in h.keys()}
    g = gains(a.src, weight_map)
    if a.dst.exists():
        shutil.rmtree(a.dst)
    a.dst.mkdir(parents=True)
    counts, t0 = {}, time.time()
    for n, f in enumerate(shards):
        sd = load_file(a.src / f)
        out = {}
        for k, t in sd.items():
            y, kind = rotate_tensor(k, t, g, q, r, hd, dev)
            out[k] = y.to("cpu").contiguous()
            counts[kind] = counts.get(kind, 0) + 1
        save_file(out, a.dst / f, metadata={"format": "pt"})
        print(f"[rotate] {n + 1}/{len(shards)} {f} {len(out)} tensors, {time.time() - t0:.0f}s", flush=True)
    for p in a.src.iterdir():
        if p.is_file() and p.suffix != ".safetensors":
            shutil.copy(p, a.dst / p.name)
    meta = {"src": str(a.src), "seed_r1": a.seed, "seed_r2": a.seed + 1, "hidden": d, "head_dim": hd,
            "q_sha256": hashlib.sha256(q.cpu().numpy().tobytes()).hexdigest()[:16],
            "r_sha256": hashlib.sha256(r.cpu().numpy().tobytes()).hexdigest()[:16],
            "counts": counts, "shards": len(shards), "wall_s": round(time.time() - t0, 1), "device": str(dev)}
    (a.dst / "rotate_stream.json").write_text(json.dumps(meta, indent=1))
    print("[rotate] done", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
