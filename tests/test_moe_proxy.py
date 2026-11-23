"""scripts/make_moe_proxy.py: pack-quantized W4 channel -> int8 values + W8A8 config (CPU, no vLLM)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("compressed_tensors")
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

spec = importlib.util.spec_from_file_location("make_moe_proxy", Path(__file__).parents[1] / "scripts/make_moe_proxy.py")
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)

W4 = {"num_bits": 4, "strategy": "channel", "symmetric": True, "type": "int", "group_size": None}
W8 = dict(W4, num_bits=8)
A8 = {"dynamic": True, "num_bits": 8, "strategy": "token", "symmetric": True, "type": "int", "group_size": None}
IGNORE = ["model.layers.0.mlp.gate", "lm_head"]
P = "model.layers.0.mlp.experts.3.down_proj"


def qcfg(w, act, fmt):
    return {"config_groups": {"group_0": {"format": fmt, "input_activations": act, "targets": ["Linear"],
                                          "weights": w}},
            "format": fmt, "ignore": IGNORE, "quant_method": "compressed-tensors"}


def test_proxy_roundtrip(tmp_path, monkeypatch):
    torch.manual_seed(0)
    n, k = 16, 64
    q = torch.randint(-8, 8, (n, k), dtype=torch.int8)
    scale = torch.rand(n, 1, dtype=torch.bfloat16)
    norm = torch.rand(k, dtype=torch.bfloat16)
    src, like, dst = tmp_path / "src", tmp_path / "like", tmp_path / "dst"
    src.mkdir()
    like.mkdir()
    save_file({f"{P}.weight_packed": pack_to_int32(q, 4), f"{P}.weight_scale": scale,
               f"{P}.weight_shape": torch.tensor([n, k]), "model.norm.weight": norm}, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps({"quantization_config": qcfg(W4, None, "pack-quantized")}))
    (src / "tokenizer.json").write_text("{}")
    (src / "DONE").write_text("")
    save_file({f"{P}.weight": torch.zeros(n, k, dtype=torch.int8), f"{P}.weight_scale": torch.zeros(n, 1, dtype=torch.bfloat16),
               "model.norm.weight": norm}, str(like / "model.safetensors"))
    (like / "config.json").write_text(json.dumps({"quantization_config": qcfg(W8, A8, "int-quantized")}))

    monkeypatch.setattr(sys, "argv", ["x", "--src", str(src), "--dst", str(dst), "--like", str(like)])
    proxy.main()

    out = {}
    for f in json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"].values():
        out.update(load_file(str(dst / f)))
    assert set(out) == {f"{P}.weight", f"{P}.weight_scale", "model.norm.weight"}
    assert out[f"{P}.weight"].dtype == torch.int8 and torch.equal(out[f"{P}.weight"], q)
    assert torch.equal(out[f"{P}.weight_scale"], scale)
    cfg = json.loads((dst / "config.json").read_text())["quantization_config"]
    assert cfg["config_groups"]["group_0"]["weights"]["num_bits"] == 8
    assert cfg["config_groups"]["group_0"]["input_activations"] == A8
    assert cfg["format"] == "int-quantized" and cfg["ignore"] == IGNORE
    assert (dst / "tokenizer.json").exists() and (dst / "DONE").exists()


def test_proxy_rejects_groupwise(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"quantization_config": qcfg(dict(W4, strategy="group", group_size=128),
                                                                             None, "pack-quantized")}))
    monkeypatch.setattr(sys, "argv", ["x", "--src", str(src), "--dst", str(tmp_path / "dst"), "--like", str(src)])
    with pytest.raises(SystemExit):
        proxy.main()
