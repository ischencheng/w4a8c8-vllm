"""scripts/make_moe_a8attn.py: config-only W4A8 attention variant of a pack-quantized W4 MoE checkpoint (CPU)."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("make_moe_a8attn", Path(__file__).parents[1] / "scripts/make_moe_a8attn.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

W4CH = {"actorder": "static", "dynamic": False, "group_size": None, "num_bits": 4, "observer": "memoryless_minmax",
        "strategy": "channel", "symmetric": True, "type": "int"}


def cfg(w=W4CH):
    return {"architectures": ["Qwen3MoeForCausalLM"],
            "quantization_config": {"config_groups": {"group_0": {"format": "pack-quantized", "input_activations": None,
                                                                  "output_activations": None, "targets": ["Linear"],
                                                                  "weights": w}},
                                    "format": "pack-quantized", "ignore": ["model.layers.0.mlp.gate", "lm_head"],
                                    "quant_method": "compressed-tensors"}}


def test_variant_targets(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(cfg()))
    (src / "model-00001.safetensors").write_bytes(b"x")
    (src / "tokenizer.json").write_text("{}")
    (src / "DONE").write_text("")
    monkeypatch.setattr(sys, "argv", ["x", "--src", str(src), "--dst", str(dst)])
    mod.main()
    q = json.loads((dst / "config.json").read_text())["quantization_config"]
    assert list(q["config_groups"]) == ["attn_w4a8", "group_0"]
    attn, rest = q["config_groups"]["attn_w4a8"], q["config_groups"]["group_0"]
    assert attn["input_activations"] == mod.A8 and rest["input_activations"] is None
    assert attn["weights"] == rest["weights"] == W4CH and rest["targets"] == ["Linear"]
    assert q["ignore"] == cfg()["quantization_config"]["ignore"]
    pat = attn["targets"][0][3:]
    for name in ("model.layers.0.self_attn.qkv_proj", "model.layers.47.self_attn.o_proj",
                 "model.layers.3.self_attn.q_proj"):
        assert re.match(pat, name), name
    for name in ("model.layers.0.mlp.experts.0.gate_proj", "model.layers.0.mlp.gate", "lm_head",
                 "model.layers.0.self_attn.attn"):
        assert not re.match(pat, name), name
    assert (dst / "model-00001.safetensors").is_symlink() and (dst / "tokenizer.json").is_symlink()
    assert (dst / "DONE").exists() and not (dst / "DONE").is_symlink()


def test_rejects_groupwise():
    with pytest.raises(SystemExit):
        mod.variant_config(cfg(dict(W4CH, strategy="group", group_size=128)))
