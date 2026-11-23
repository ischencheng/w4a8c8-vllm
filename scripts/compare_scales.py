"""Compare two static-scale files layer by layer (e.g. TP=1 vs TP=2 calibration).

    python3 scripts/compare_scales.py a.safetensors b.safetensors [label]  -> $OUT/compare_scales[_label].json

Reads both formats: GQA scales (scales.save: k_scale / v_scale / k_mu per layer name) and MLA latent
scales (mla_capture.py: "<layer>|c_scale", "|c_mu", "|kpe_scale").
"""
import json
import os
import sys

from kvq import scales


def load(path):
    from safetensors.torch import load_file

    flat = load_file(path)
    if not any(k.endswith("|c_scale") for k in flat):  # both formats use "<layer>|<field>" keys
        return scales.load(path)
    out = {}
    for k, t in flat.items():  # MLA: "<layer>|<field>"
        i, field = k.split("|")
        out.setdefault(int(i), {})[field] = t
    return out


def main(a_path, b_path, label=None):
    a, b = load(a_path), load(b_path)
    assert a.keys() == b.keys()
    worst, per_layer = {}, {}
    for name in a:
        for k in a[name]:
            x, y = a[name][k].float(), b[name][k].float()
            if k.endswith("_mu"):  # the mean is near 0 in many channels: measure the shift in quantization steps
                rel = ((x - y).abs() / a[name][k[:-2] + "scale"].float()).max().item()
            else:
                rel = ((x - y).abs() / x.abs().clamp(min=1e-6)).max().item()
            worst[k] = max(worst.get(k, 0.0), rel)
            per_layer.setdefault(name, {})[k] = rel
    # *_scale: max relative difference; *_mu: max difference in units of a's matching scale
    res = {"a": a_path, "b": b_path, "layers": len(a), "max_rel_diff": worst, "per_layer": per_layer}
    print(json.dumps({k: v for k, v in res.items() if k != "per_layer"}, indent=1))
    with open(f"{os.environ['OUT']}/compare_scales{'_' + label if label else ''}.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
