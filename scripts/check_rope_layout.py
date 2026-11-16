"""Check kvq.rope.layout_from_config (HF config) against the RotaryEmbedding vLLM actually builds.

    python3 scripts/check_rope_layout.py [models...]

Per model: the layout derived from AutoConfig, then the same model loaded in vLLM with dummy weights
(no checkpoint download) and kvq.rope.runtime_layout read off its first RotaryEmbedding. Each model
runs in its own process. Writes $OUT/rope_layout.json.
"""
import json
import os
import subprocess
import sys

MODELS = ["Qwen/Qwen2.5-7B-Instruct", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "tiiuae/Falcon3-7B-Instruct",
          "microsoft/Phi-3.5-mini-instruct", "stabilityai/stablelm-3b-4e1t", "EleutherAI/gpt-j-6b",
          "THUDM/GLM-4-9B-0414"]


def one(model):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from transformers import AutoConfig
    from vllm import LLM

    from kvq import rope

    cfg = AutoConfig.from_pretrained(model)
    out = {"model": model, "model_type": cfg.model_type, "config": rope.layout_from_config(cfg)}
    llm = LLM(model, load_format="dummy", enforce_eager=True, max_model_len=1024, gpu_memory_utilization=0.6)
    out["runtime"] = llm.collective_rpc(rope.runtime_layout)[0]
    c, r = out["config"], out["runtime"]
    out["match"] = c is not None and r is not None and all(c[k] == r[k] for k in ("style", "rotary_dim", "head_dim"))
    print("RESULT " + json.dumps(out), flush=True)


def main():
    if sys.argv[1:2] == ["--one"]:
        return one(sys.argv[2])
    rows = []
    for model in sys.argv[1:] or MODELS:
        p = subprocess.run([sys.executable, __file__, "--one", model], capture_output=True, text=True)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
        rows.append(json.loads(line[7:]) if line else {"model": model, "error": (p.stdout + p.stderr)[-1500:]})
        print(json.dumps(rows[-1]), flush=True)
    with open(f"{os.environ['OUT']}/rope_layout.json", "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
