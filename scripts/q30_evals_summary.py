"""Summarize the 30B-A3B multi-dataset runs (scripts/ext_30b.sh evals, results/55-q30-ev-<arm>).

    python3 scripts/q30_evals_summary.py > results/55-q30-evals-summary.json

Per task and arm: accuracy, truncated, unparsed, mean tokens, wall time. Paired comparisons
(scripts/eval_summary.py: flips and a bootstrap over questions; GPQA is avg@8): every arm against BF16, W4A8C8
against W4A8, and the AIME / UltraChat scales against the GSM8K ones. MMLU also has a second run of every arm with
the prompts shuffled (results/55-q30-o1-<arm>, ext_30b.sh mmlu_o1): each arm's run against its own rerun (the
noise), the reruns against BF16's rerun, and both runs pooled as two samples per question. "w4a16_split": the
Humming W4A16 run on the same QDA round-1 weights (results/56-q30-w4a16, HumanEval / GPQA / GSM8K) against BF16 and
W4A8, which splits W4A8's loss into the 4-bit weights and the INT8 activations, plus the W8A8 HumanEval run
(results/58-q30-w8a8) against BF16 and W4A16, which places the code loss at the step from 8-bit to 4-bit weights. GSM8K goes through scripts/paired_runs.py
on the per-question files of 44-v033-moe4, 46-v033-accqda and the two new runs. The scale files are compared
channel by channel (b / a) with a small safetensors reader, so this runs without numpy or torch.
"""
import json
import struct
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import eval_summary  # noqa: E402

R = Path("results")
ARMS = ["bf16", "c8_math", "c8_aime", "c8_chat", "w4a8", "w4a8c8"]
TASKS = ["humaneval", "mmlu", "ceval", "gpqa"]
PAIRS = [(a, "bf16") for a in ARMS[1:]] + [("w4a8c8", "w4a8"), ("c8_aime", "c8_math"), ("c8_chat", "c8_math")]
GSM8K = {"bf16": [R / "44-v033-moe4/bf16"], "c8_math": [R / "44-v033-moe4/bf16_c8"],
         "c8_aime": [R / "55-q30-ev-c8_aime/c8_aime"], "c8_chat": [R / "55-q30-ev-c8_chat/c8_chat"],
         "w4a8": [R / "46-v033-accqda/qda_a8_r1", R / "46-v033-accqda/qda_a8_r2"],
         "w4a8c8": [R / "46-v033-accqda/qda_a8c8_r1", R / "46-v033-accqda/qda_a8c8_r2"]}
SCALES = {"math": R / "44-v033-moe4/scales/qwen3-30b-a3b/math_per_channel_rope_pair.safetensors",
          "aime": R / "55-q30-ev-c8_aime/scales/aime_per_channel_rope_pair.safetensors",
          "chat": R / "55-q30-ev-c8_chat/scales/chat_per_channel_rope_pair.safetensors"}


def read_f32(path):
    """{name: flat list} from a safetensors file of F32 tensors."""
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        assert v["dtype"] == "F32", (k, v["dtype"])
        a, b = v["data_offsets"]
        out[k] = array("f", raw[8 + n + a:8 + n + b]).tolist()
    return out


def scale_ratios(a_path, b_path):
    """Per field (k_scale / v_scale): quantiles of b / a over every channel of every layer."""
    a, b = read_f32(a_path), read_f32(b_path)
    assert a.keys() == b.keys()
    res = {}
    for field in ("k_scale", "v_scale"):
        r = sorted(y / x for k in a if k.endswith("|" + field) for x, y in zip(a[k], b[k]) if x > 0)
        q = lambda p: r[min(len(r) - 1, int(p * len(r)))]  # noqa: E731
        res[field] = {"channels": len(r), "min": r[0], "p05": q(0.05), "median": q(0.5), "p95": q(0.95), "max": r[-1],
                      "frac_b_larger": sum(x > 1 for x in r) / len(r)}
    return res


def main():
    out = {"arms": {}, "pairs": {}, "gsm8k": {}, "scales": {}}
    for t in TASKS:
        for arm in ARMS:
            j = json.loads((R / f"55-q30-ev-{arm}/eval_{arm}_{t}.json").read_text())
            out["arms"].setdefault(t, {})[arm] = {k: j.get(k) for k in ("accuracy", "n_prompts", "n_samples",
                                                                         "truncated", "unparsed", "wall_s", "gen_tokens")}
        for b, a in PAIRS:
            s = eval_summary.summarize(str(R / f"55-q30-ev-{a}/eval_{a}_{t}.jsonl"),
                                       str(R / f"55-q30-ev-{b}/eval_{b}_{t}.jsonl"))
            keep = ("acc_a", "acc_b", "diff_b_minus_a", "diff_ci95", "gained", "lost", "identical_outputs",
                    "truncated_a", "truncated_b", "unparsed_a", "unparsed_b", "mean_tokens_a", "mean_tokens_b")
            out["pairs"].setdefault(t, {})[f"{b} - {a}"] = {k: s[k] for k in keep if k in s}
        print(f"[done] {t}", file=sys.stderr)
    keep = ("acc_a", "acc_b", "diff_b_minus_a", "diff_ci95", "gained", "lost", "identical_outputs", "truncated_a",
            "truncated_b")
    run1 = lambda a: str(R / f"55-q30-ev-{a}/eval_{a}_mmlu.jsonl")  # noqa: E731
    run2 = lambda a: str(R / f"55-q30-o1-{a}/eval_{a}_o1_mmlu.jsonl")  # noqa: E731
    noise = out["mmlu_noise"] = {"self": {}, "rerun_pairs": {}, "pooled_pairs": {}}
    for a in ARMS:
        s = eval_summary.summarize(run1(a), run2(a))
        noise["self"][a] = {k: s[k] for k in keep}
    for b, a in PAIRS:
        s = eval_summary.summarize(run2(a), run2(b))
        noise["rerun_pairs"][f"{b} - {a}"] = {k: s[k] for k in keep}
    with tempfile.TemporaryDirectory() as tmp:
        for a in ARMS:
            Path(tmp, f"{a}.jsonl").write_text(Path(run1(a)).read_text() + Path(run2(a)).read_text())
        for b, a in PAIRS:
            s = eval_summary.summarize(f"{tmp}/{a}.jsonl", f"{tmp}/{b}.jsonl")
            noise["pooled_pairs"][f"{b} - {a}"] = {k: s[k] for k in ("acc_a", "acc_b", "diff_b_minus_a", "diff_ci95")}
    print("[done] mmlu noise", file=sys.stderr)
    split = out["w4a16_split"] = {}
    other = {"w4a16": "56-q30-w4a16", "w8a8": "58-q30-w8a8"}
    path = lambda a, t: str(R / (f"{other[a]}/eval_{a}_{t}.jsonl" if a in other  # noqa: E731
                                 else f"55-q30-ev-{a}/eval_{a}_{t}.jsonl"))
    for t in ("humaneval", "gpqa"):
        for b, a in (("w4a16", "bf16"), ("w4a8", "w4a16"), ("w4a8c8", "w4a16")):
            s = eval_summary.summarize(path(a, t), path(b, t))
            split.setdefault(t, {})[f"{b} - {a}"] = {k: s[k] for k in keep if k in s}
    for b, a in (("w8a8", "bf16"), ("w4a16", "w8a8")):  # 58-q30-w8a8: HumanEval only
        s = eval_summary.summarize(path(a, "humaneval"), path(b, "humaneval"))
        split["humaneval"][f"{b} - {a}"] = {k: s[k] for k in keep if k in s}
    GSM8K["w4a16_humming"] = [R / "56-q30-w4a16/w4a16"]
    GSM8K["w4a16_marlin"] = [R / "46-v033-accqda/qda_w4a16"]
    GSM8K["w4a16_both"] = GSM8K["w4a16_humming"] + GSM8K["w4a16_marlin"]
    for b, a in PAIRS:
        p = subprocess.run([sys.executable, "scripts/paired_runs.py", "--a", *map(str, GSM8K[a]),
                            "--b", *map(str, GSM8K[b])], capture_output=True, text=True, check=True)
        out["gsm8k"][f"{b} - {a}"] = json.loads(p.stdout)
    for b, a in (("w4a16_humming", "bf16"), ("w4a16_marlin", "bf16"), ("w4a16_both", "bf16"),
                 ("w4a8", "w4a16_humming"), ("w4a8", "w4a16_both"), ("w4a16_humming", "w4a16_marlin")):
        p = subprocess.run([sys.executable, "scripts/paired_runs.py", "--a", *map(str, GSM8K[a]),
                            "--b", *map(str, GSM8K[b])], capture_output=True, text=True, check=True)
        split.setdefault("gsm8k", {})[f"{b} - {a}"] = json.loads(p.stdout)
    for k in ("aime", "chat"):
        out["scales"][f"{k} / math"] = scale_ratios(SCALES["math"], SCALES[k])
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
