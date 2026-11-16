"""Host dependence of the float32 RoPE-pair derivation: CPU, torch's vector ISA, and whether re-deriving
the K scales from the saved stats on this host matches the files eval_long_kv.py wrote.

    python3 scripts/check_pair_host.py
"""
import json
import os
import platform

import torch

from kvq import scales

cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "?")
res = {"cpu": cpu, "machine": platform.machine(), "torch_cpu_capability": torch.backends.cpu.get_cpu_capability()}
for tag in ("qwen2.5-7b", "r1-distill-qwen-7b"):
    st = torch.load(f"/cache/scales/{tag}/math.stats.pt", map_location="cpu")["stats"]
    f = scales.load(f"/cache/scales/{tag}/math_per_channel_rope_pair.safetensors")
    d = {n: scales.from_stats_rope_pair(s, 128, "neox") for n, s in st.items()}
    res[tag] = {"k_layers_bit_equal": sum(torch.equal(d[n]["k_scale"], f[n]["k_scale"]) for n in st),
                "v_layers_bit_equal": sum(torch.equal(d[n]["v_scale"], f[n]["v_scale"]) for n in st),
                "layers": len(st)}
print(json.dumps(res))
with open(f"{os.environ['OUT']}/pair_host.json", "w") as fh:
    json.dump(res, fh, indent=1)
