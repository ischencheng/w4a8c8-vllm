"""MLA at long context: does a static scale calibrated on short GSM8K answers hold thousands of tokens later?

    python3 scripts/mla_long.py capture [--len 16384]
        one long wikitext-2 (test) sequence through DeepSeek-V2-Lite, prefill only; every cached latent row
        (kv_c 512, post-RoPE k_pe 64) is kept and quantized offline with the calibrated scales. Relative error
        ||x_hat - x|| / ||x|| and clipped fraction per position bucket, per layer.
    python3 scripts/mla_long.py nll --label L [--env KVQ_MLA=fakequant --env ...]
        teacher-forced NLL of the same sequence per position bucket. Prefill runs in 512-token chunks, so all but
        the current chunk's keys come from the (fake-quantized) cache.

k_pe variants: per-channel absmax (what KVQ_MLA_ROPE=1 used), one absmax per RoPE pair (kvq/mla.py
rope_pair_absmax) with interleaved pairs (2i, 2i+1, how vLLM rotates DeepSeek's k_pe) and, as a check of
the pairing, with neox pairs (i, i+32). kv_c is not rotated.
"""
import argparse
import json
import os
import sys

BUCKETS = [0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
ROOT = "/cache/mla/dsv2-lite"
MODEL = "deepseek-ai/DeepSeek-V2-Lite-Chat"


def long_tokens(n):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("".join(ds["text"]), add_special_tokens=False)["input_ids"]
    assert len(ids) >= n - 1, len(ids)
    return [tok.bos_token_id] + ids[: n - 1]


def buckets(n):
    return [(a, min(b, n)) for a, b in zip(BUCKETS, BUCKETS[1:]) if a < n]


def llm(n, **kw):
    from vllm import LLM

    return LLM(MODEL, enforce_eager=True, max_model_len=n + 16, gpu_memory_utilization=0.85, seed=0,
               trust_remote_code=True, attention_config={"backend": "TRITON_MLA"}, **kw)


def capture(args):
    os.environ.update({"KVQ_MLA": "capture", "KVQ_CAPTURE_MAX_TOKENS": str(args.len + 64), "KVQ_DUMP_LAYERS": "",
                       "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    import torch
    from vllm import SamplingParams

    from kvq import mla, quant

    ids = long_tokens(args.len)
    engine = llm(args.len)
    engine.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, temperature=0))
    rec = engine.collective_rpc(mla.collect)[0]
    del engine

    def err(x, scale, mu=None):
        """x [T, C] fp32 -> per-token relative error and clipped fraction."""
        mu = torch.zeros_like(scale) if mu is None else mu
        y = (x - mu) / scale
        xh = quant.dequantize(quant.quantize(x - mu, scale), scale) + mu
        return ((xh - x).norm(dim=-1) / x.norm(dim=-1).clamp(min=1e-12)), (y.abs() > quant.QMAX + 0.5).float().mean(-1)

    calib = {name: mla.load_static(f"{ROOT}/{f}.safetensors", "cpu") for name, f in
             (("plain", "scales"), ("smooth", "scales_smooth"))}
    res = {"len": args.len, "buckets": buckets(args.len), "layers": {}}
    for i in sorted(rec["samples"]):
        c = rec["samples"][i]["c"].float()
        kpe = rec["samples"][i]["kpe"].float()
        assert c.shape[0] == args.len, (c.shape, args.len)
        ks = calib["plain"][i]["kpe_scale"]
        kabs = ks * quant.QMAX
        variants = {
            "c_plain": err(c, calib["plain"][i]["c_scale"]),
            "c_smooth": err(c, calib["smooth"][i]["c_scale"], calib["smooth"][i]["c_mu"]),
            "kpe_per_channel": err(kpe, ks),
            "kpe_pair_interleaved": err(kpe, quant.scale_from_absmax(mla.rope_pair_absmax(kabs, "interleaved"))),
            "kpe_pair_neox": err(kpe, quant.scale_from_absmax(mla.rope_pair_absmax(kabs, "neox"))),
            # this sequence's own per-channel absmax: the best a static per-channel scale could do here
            "kpe_oracle_per_channel": err(kpe, quant.scale_from_absmax(kpe.abs().amax(0))),
        }
        lay = {}
        for name, (rel, clip) in variants.items():
            lay[name] = {"rel": [rel[a:b].mean().item() for a, b in res["buckets"]],
                         "clip": [clip[a:b].mean().item() for a, b in res["buckets"]]}
        # how far the long sequence goes past the calibrated range: channel absmax and pair-norm max, as a
        # ratio to calibration (the right pairing keeps the pair norm near its calibrated bound)
        lay["range_ratio"] = {
            "channel_max": (kpe.abs().amax(0) / kabs).max().item(),
            "pair_interleaved_max": (kpe.reshape(-1, 32, 2).norm(dim=-1).amax(0)
                                     / kabs.reshape(32, 2).norm(dim=-1)).max().item(),
            "pair_neox_max": (torch.sqrt(kpe[:, :32] ** 2 + kpe[:, 32:] ** 2).amax(0)
                              / torch.sqrt(kabs[:32] ** 2 + kabs[32:] ** 2)).max().item(),
            "c_channel_max": (c.abs().amax(0) / (calib["plain"][i]["c_scale"] * quant.QMAX)).max().item(),
        }
        res["layers"][i] = lay
    names = [k for k in res["layers"][0] if k != "range_ratio"]
    res["mean_over_layers"] = {n: {m: [sum(res["layers"][i][n][m][b] for i in res["layers"]) / len(res["layers"])
                                       for b in range(len(res["buckets"]))] for m in ("rel", "clip")} for n in names}
    res["max_over_layers"] = {n: {m: [max(res["layers"][i][n][m][b] for i in res["layers"])
                                      for b in range(len(res["buckets"]))] for m in ("rel", "clip")} for n in names}
    res["range_ratio_max_over_layers"] = {k: max(res["layers"][i]["range_ratio"][k] for i in res["layers"])
                                          for k in res["layers"][0]["range_ratio"]}
    out = os.environ["OUT"]
    with open(f"{out}/mla_long_capture.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("buckets", "mean_over_layers", "range_ratio_max_over_layers")}, indent=1))
    plot(res, f"{out}/mla_long_quant_error.png")


def plot(res, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [f"{a}-{b}" for a, b in res["buckets"]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for name, st in res["mean_over_layers"].items():
        ax[0].plot(x, [100 * v for v in st["rel"]], marker="o", label=name)
        ax[1].plot(x, [100 * v for v in res["max_over_layers"][name]["rel"]], marker="o", label=name)
    for a, t in zip(ax, ("mean over 27 layers", "worst layer")):
        a.set_title(f"relative quantization error by position ({t})")
        a.set_ylabel("%")
        a.set_xlabel("token position")
        a.tick_params(axis="x", rotation=45)
        a.set_yscale("log")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def nll(args):
    for kv in args.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import SamplingParams

    ids = long_tokens(args.len)
    engine = llm(args.len, max_num_batched_tokens=512)
    out = engine.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0))
    lp = out[0].prompt_logprobs
    nl = [-lp[t][ids[t]].logprob for t in range(1, len(ids))]  # position t predicted from 0..t-1
    res = {"label": args.label, "env": args.env, "len": args.len, "buckets": buckets(args.len),
           "nll": [sum(nl[max(a, 1) - 1:b - 1]) / len(nl[max(a, 1) - 1:b - 1]) for a, b in buckets(args.len)],
           "nll_all": sum(nl) / len(nl)}
    print(json.dumps(res, indent=1))
    with open(f"{os.environ['OUT']}/mla_long_nll_{args.label}.json", "w") as f:
        json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["capture", "nll"])
    ap.add_argument("--len", type=int, default=16384)
    ap.add_argument("--label", default="bf16")
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    capture(args) if args.mode == "capture" else nll(args)


if __name__ == "__main__":
    main()
