"""W4A8 accuracy proxy: a channelwise symmetric W4 checkpoint stored as W8A8-INT8, so vLLM serves it with its
INT8 kernels (Triton INT8 MoE for the experts, CUTLASS INT8 GEMM for the dense layers).

    python3 scripts/make_moe_proxy.py --src /wq/ckpt/moe_w4ch --dst /cache/ckpt/moe_w4ch_int8proxy \
        [--like /wq/ckpt/moe_w8a8]

The source is pack-quantized (8 int4 values per int32, compressed-tensors' pack_to_int32 layout). Each
<prefix>.weight_packed is unpacked with compressed-tensors' unpack_from_int32 into int8 values in [-8, 7] and saved
as <prefix>.weight; <prefix>.weight_scale (one scale per output channel) is kept, <prefix>.weight_shape dropped.
The quantization_config becomes that of --like (8-bit channel weights, dynamic per-token INT8 activations,
int-quantized), with the source's ignore list. Since the scales and integers are unchanged, the INT8 kernels compute
the same products as a W4A8 kernel would (int32 accumulation, per-channel x per-token scales); only the order of
the final rounding can differ.

--like also serves as a check: one converted layer's tensor names, dtypes and shapes must match that checkpoint's.
The source Volume is never written.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SHARD_BYTES = 4 << 30


def unpack_w4(packed: torch.Tensor, shape) -> torch.Tensor:
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q = unpack_from_int32(packed.to(dev), 4, torch.Size([int(s) for s in shape])).to(torch.int8)
    lo, hi = q.min().item(), q.max().item()
    assert -8 <= lo and hi <= 7, (lo, hi)
    return q.cpu()


def convert_tensors(get, keys):
    """get(name) -> tensor. Yields (name, tensor) of the converted checkpoint."""
    keys = set(keys)
    for k in sorted(keys):
        if k.endswith(".weight_shape"):
            continue
        if k.endswith(".weight_packed"):
            prefix = k[: -len(".weight_packed")]
            yield prefix + ".weight", unpack_w4(get(k), get(prefix + ".weight_shape").tolist())
            continue
        if k.endswith(".weight_zero_point"):
            raise SystemExit(f"{k}: the proxy needs symmetric weights")
        yield k, get(k)


def files_of(d: Path):
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        return sorted({d / f for f in json.loads(idx.read_text())["weight_map"].values()})
    return sorted(d.glob("*.safetensors"))


def header(d: Path):
    out = {}
    for f in files_of(d):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                sl = h.get_slice(k)
                out[k] = (sl.get_dtype(), list(sl.get_shape()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--like", type=Path, default=Path("/wq/ckpt/moe_w8a8"))
    a = ap.parse_args()
    cfg = json.loads((a.src / "config.json").read_text())
    q = cfg["quantization_config"]
    for name, g in q["config_groups"].items():
        w = g["weights"]
        if not (w["num_bits"] == 4 and w["strategy"] == "channel" and w["symmetric"] and w["type"] == "int"):
            raise SystemExit(f"{name}: needs symmetric per-channel int4 weights, got {w}")
        if g.get("input_activations"):
            raise SystemExit(f"{name}: already has input activations")
    like_q = json.loads((a.like / "config.json").read_text())["quantization_config"]
    like_hdr = header(a.like)
    new_q = dict(like_q, ignore=q.get("ignore", []))

    if a.dst.exists():
        shutil.rmtree(a.dst)
    a.dst.mkdir(parents=True)
    src_files = files_of(a.src)
    handles = [safe_open(f, "pt") for f in src_files]
    where = {k: h for h in handles for k in h.keys()}

    weight_map, shard, size, n = {}, {}, 0, 0
    checked = 0

    def flush():
        nonlocal shard, size, n
        if shard:
            n += 1
            fname = f"model-{n:05d}.safetensors"
            save_file(shard, str(a.dst / fname), metadata={"format": "pt"})
            weight_map.update({k: fname for k in shard})
            print(f"[proxy] wrote {fname}: {len(shard)} tensors, {size / 2**30:.2f} GiB", flush=True)
        shard, size = {}, 0

    for k, t in convert_tensors(lambda name: where[name].get_tensor(name), where):
        if k in like_hdr:  # cast scales etc. to the reference dtype; compare names / dtypes / shapes
            ref_dtype, ref_shape = like_hdr[k]
            dt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I8": torch.int8}.get(ref_dtype)
            if dt is not None and t.dtype != dt and t.is_floating_point():
                t = t.to(dt)
            if list(t.shape) != ref_shape or (dt is not None and t.dtype != dt):
                raise SystemExit(f"{k}: {t.dtype} {list(t.shape)} vs {a.like}: {ref_dtype} {ref_shape}")
            checked += 1
        shard[k] = t.contiguous()
        size += t.numel() * t.element_size()
        if size >= SHARD_BYTES:
            flush()
    flush()
    missing = sorted(set(like_hdr) - set(weight_map))
    extra = sorted(set(weight_map) - set(like_hdr))
    if missing or extra:
        raise SystemExit(f"tensor names differ from {a.like}: missing {missing[:5]} extra {extra[:5]}")

    (a.dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    for f in a.src.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name not in ("config.json", "DONE",
                                                                         "model.safetensors.index.json"):
            shutil.copy2(f, a.dst / f.name)
    cfg["quantization_config"] = new_q
    (a.dst / "config.json").write_text(json.dumps(cfg, indent=2))
    meta = {"src": str(a.src), "like": str(a.like), "tensors": len(weight_map), "checked_against_like": checked,
            "converted": "pack-quantized W4 channel -> int-quantized int8 values in [-8, 7] + W8A8 config"}
    (a.dst / "proxy.json").write_text(json.dumps(meta, indent=1))
    (a.dst / "DONE").write_text("")
    print("[proxy] " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
