"""Compare rotate_stream.py with QDA's own rotate on the tensors a QDA build stores unquantized (router, lm_head,
embed_tokens, norms): run rotate_stream's per-tensor path on the original checkpoint and diff against the build."""
import glob, json, sys, importlib.util
from pathlib import Path
import torch
from safetensors import safe_open
spec = importlib.util.spec_from_file_location("rs", sys.argv[1]); rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
src, built = Path(sys.argv[2]), Path(sys.argv[3])
cfg = json.loads((src / "config.json").read_text())
d = cfg["hidden_size"]; hd = cfg.get("head_dim") or d // cfg["num_attention_heads"]
q, r = rs.orthogonal(d, 0), rs.orthogonal(hd, 1)
wm = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
g = rs.gains(src, wm)
def get(dirp, name):
    for f in glob.glob(str(dirp / "*.safetensors")):
        with safe_open(f, "pt") as h:
            if name in h.keys():
                return h.get_tensor(name)
    raise KeyError(name)
L = cfg["num_hidden_layers"]
names = ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"] + \
        [f"model.layers.{i}.mlp.gate.weight" for i in (0, L // 2, L - 1)] + \
        [f"model.layers.{i}.input_layernorm.weight" for i in (0, L - 1)]
worst = 0
for n in names:
    with safe_open(src / wm[n], "pt") as h:
        t = h.get_tensor(n)
    mine, kind = rs.rotate_tensor(n, t, g, q, r, hd, torch.device("cpu"))
    theirs = get(built, n)
    eq = (mine == theirs).float().mean().item()
    diff = (mine.float() - theirs.float()).abs().max().item()
    worst = max(worst, diff)
    print(f"{n:45s} {kind:8s} dtype {mine.dtype}/{theirs.dtype} bit-equal {eq*100:.4f}%  max|diff| {diff:.3e}  scale {theirs.float().abs().max().item():.3e}", flush=True)
print("WORST", worst)
