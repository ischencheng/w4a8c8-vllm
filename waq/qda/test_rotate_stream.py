"""Function check of rotate_stream.py on tiny random Qwen3 / Qwen3-MoE models in fp32: logits before and after. Run from a scratch dir with wa-quant's .venv (transformers 5): python <repo>/waq/qda/test_rotate_stream.py"""
import json, sys, importlib.util
from pathlib import Path
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3MoeConfig, Qwen3ForCausalLM, Qwen3MoeForCausalLM

spec = importlib.util.spec_from_file_location("rs", Path(__file__).with_name("rotate_stream.py"))
rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)

def orth(d, seed):  # QDA's randomized Sylvester Hadamard (d a power of two)
    g = torch.Generator().manual_seed(seed)
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    s = torch.randint(0, 2, (d,), generator=g).double() * 2 - 1
    return s[:, None] * h / d ** 0.5
rs.orthogonal = orth

def per_expert_state(model):
    """transformers 5 holds fused expert banks; write the hub layout (one tensor per expert)."""
    out = {}
    for k, v in model.state_dict().items():
        if ".mlp.experts.gate_up_proj" in k:
            pre = k.rsplit(".gate_up_proj", 1)[0]
            E, two_i, D = v.shape
            for e in range(E):
                out[f"{pre}.{e}.gate_proj.weight"] = v[e, : two_i // 2].clone()
                out[f"{pre}.{e}.up_proj.weight"] = v[e, two_i // 2 :].clone()
        elif ".mlp.experts.down_proj" in k:
            pre = k.rsplit(".down_proj", 1)[0]
            for e in range(v.shape[0]):
                out[f"{pre}.{e}.down_proj.weight"] = v[e].clone()
        else:
            out[k] = v.clone()
    return out

def run(name, cfg, cls):
    torch.manual_seed(0)
    m = cls(cfg).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n:
                p.copy_(1 + 0.5 * torch.randn_like(p))  # non-trivial gains, so folding is tested
    src, dst = Path(f"{name}_src"), Path(f"{name}_dst")
    src.mkdir(exist_ok=True)
    sd = per_expert_state(m)
    print(name, "keys e.g.", [k for k in sd if "layers.0.mlp" in k][:4])
    # two shards, to exercise gains read across files
    keys = sorted(sd); half = len(keys) // 2
    wm = {k: ("model-00001-of-00002.safetensors" if i < half else "model-00002-of-00002.safetensors") for i, k in enumerate(keys)}
    for f in set(wm.values()):
        save_file({k: sd[k].contiguous() for k in keys if wm[k] == f}, src / f, metadata={"format": "pt"})
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    m.config.save_pretrained(src)
    sys.argv = ["rotate_stream.py", "--src", str(src), "--dst", str(dst), "--device", "cpu"]
    rs.main()
    r = cls.from_pretrained(dst, torch_dtype=torch.float32).eval()
    o = cls.from_pretrained(src, torch_dtype=torch.float32).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 24), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        a, b = o(ids).logits, r(ids).logits
    diff = (a - b).abs().max().item()
    print(f"{name}: max |logit diff| {diff:.3e}, logit scale {a.abs().max().item():.3f}, "
          f"argmax equal {torch.equal(a.argmax(-1), b.argmax(-1))}")
    rsd = r.state_dict()
    print(name, "norms ones:", all(torch.allclose(v, torch.ones_like(v)) for k, v in rsd.items() if k.endswith("layernorm.weight") or k == "model.norm.weight"))
    return diff

moe = Qwen3MoeConfig(vocab_size=128, hidden_size=64, intermediate_size=96, moe_intermediate_size=32, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_experts=4, num_experts_per_tok=2,
                     tie_word_embeddings=False, norm_topk_prob=True, max_position_embeddings=128)
dense = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, tie_word_embeddings=False, max_position_embeddings=128)
d1 = run("moe", moe, Qwen3MoeForCausalLM)
d2 = run("dense", dense, Qwen3ForCausalLM)
assert d1 < 1e-4 and d2 < 1e-4, (d1, d2)
print("OK")
