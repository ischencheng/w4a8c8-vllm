"""R1 folded into a QDA build? Norm weights should be ones; each router row's norm should equal the original
router row's norm after the RMSNorm gain is folded in (an orthogonal rotation keeps row norms)."""
import glob, json, sys, torch
from safetensors import safe_open
out, orig = sys.argv[1], sys.argv[2]
def tensors(d, names):
    res = {}
    for f in glob.glob(d + "/*.safetensors"):
        with safe_open(f, "pt") as h:
            for n in names:
                if n in h.keys():
                    res[n] = h.get_tensor(n).float()
    return res
names = ["model.norm.weight"] + [f"model.layers.{i}.{k}" for i in (0, 23, 47) for k in
         ("input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate.weight",
          "self_attn.q_norm.weight", "self_attn.k_norm.weight")]
q, o = tensors(out, names), tensors(orig, names)
for n in names:
    if "layernorm" in n or n == "model.norm.weight":
        t = q[n]; print(n, "quantized min/max", round(t.min().item(), 6), round(t.max().item(), 6))
for i in (0, 23, 47):
    g = f"model.layers.{i}.mlp.gate.weight"; gam = o[f"model.layers.{i}.post_attention_layernorm.weight"]
    ref = (o[g] * gam[None, :]).norm(dim=1); got = q[g].norm(dim=1)
    same_as_orig = torch.allclose(q[g], o[g])
    print(g, "row-norm max rel diff", round(((got - ref).abs() / ref).max().item(), 5), "unchanged from original:", same_as_orig)
    for k in ("q_norm", "k_norm"):
        n = f"model.layers.{i}.self_attn.{k}.weight"
        print(n, "equal to original:", torch.allclose(q[n], o[n]))
print("architectures", json.load(open(out + "/config.json"))["architectures"])
