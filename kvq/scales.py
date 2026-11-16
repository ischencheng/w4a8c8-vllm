"""Static KV scales: compute from calibration stats, merge the stats of TP / PP / DP ranks,
save/load, shard for TP.

File format (safetensors): "<layer_name>|k_scale", "|v_scale" and optional
"|k_mu", each [num_kv_heads_total, D] for per_channel or [num_kv_heads_total, 1]
for per_head. Scales are the dequantization step (x ~= q * scale).
"""
import torch
from safetensors.torch import load_file, save_file

from kvq import quant


def from_stats(st, samples=None, granularity="per_channel", method="max", smooth_k=False):
    """One layer's static scales from capture stats (+ sampled rows for quantiles)."""
    out = {}
    mu = None
    if smooth_k:
        mu = (st["k_sum"] / st["tokens"]).float()
        out["k_mu"] = mu
    for side in ("k", "v"):
        if side == "k" and mu is not None:
            amax = torch.maximum(st["k_max"] - mu, mu - st["k_min"])
        else:
            amax = st[f"{side}_absmax"].float()
        if method != "max":
            q = float(method[1:])                     # "q0.999"
            x = samples[side].float()
            if side == "k" and mu is not None:
                x = x - mu
            amax = quant.absmax(x, "per_channel", quantile=q)[0]
        if granularity == "per_head":
            amax = amax.amax(-1, keepdim=True)
        out[f"{side}_scale"] = quant.scale_from_absmax(amax)
    return out


def save(path, scales):
    save_file({f"{name}|{k}": v.contiguous().float() for name, d in scales.items() for k, v in d.items()}, path)


def load(path, device="cpu"):
    out = {}
    for key, t in load_file(path, device=device).items():
        name, field = key.split("|")
        out.setdefault(name, {})[field] = t
    return out


def shard(t, tp_rank, tp_size):
    """Rows (kv heads) of this TP rank. With fewer kv heads than ranks vLLM replicates them."""
    h = t.shape[0]
    if h >= tp_size:
        assert h % tp_size == 0
        n = h // tp_size
        return t[tp_rank * n:(tp_rank + 1) * n]
    return t[tp_rank * h // tp_size:tp_rank * h // tp_size + 1]


def _concat_tp(ranks, num_kv_heads):
    """The TP ranks of one pipeline stage of one DP replica: each saw only its own kv heads, so stats
    and sampled rows are concatenated along heads in rank order. When kv heads < ranks, vLLM
    replicates each head on tp / num_kv_heads ranks (the same tokens): keep one replica."""
    ranks = sorted(ranks, key=lambda r: r.get("tp_rank", 0))
    tp = len(ranks)
    if tp > num_kv_heads:
        ranks = ranks[:: tp // num_kv_heads]
    if len(ranks) == 1:
        return ranks[0]["stats"], ranks[0]["samples"]
    stats, samples = {}, {}
    for name in ranks[0]["stats"]:
        parts = [r["stats"][name] for r in ranks]
        stats[name] = {"tokens": parts[0]["tokens"],
                       **{k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0] if k != "tokens"}}
        samples[name] = {side: torch.cat([r["samples"][name][side] for r in ranks], dim=1) for side in "kv"}
    return stats, samples


def _combine_replicas(parts):
    """One layer's stats from DP replicas that saw different requests: they combine like one pass over
    all their tokens (max of maxima, min of minima, sums and token counts added)."""
    out = {"tokens": sum(p["tokens"] for p in parts)}
    for k in parts[0]:
        if k == "tokens":
            continue
        x = torch.stack([p[k] for p in parts])
        out[k] = x.sum(0) if k.endswith("_sum") else x.amin(0) if k.endswith("_min") else x.amax(0)
    return out


def merge_ranks(records, num_kv_heads):
    """Calibration stats of every rank (capture.collect) -> one set for the whole model.

    Each rank recorded only what it wrote into its own KV cache:
      TP  a slice of the kv heads         -> concatenated along heads (_concat_tp)
      PP  the layers of its stage          -> united by layer name
      DP  its own requests (also the DP attention ranks under EP; their dummy batches write
          padding slots, which capture skips) -> combined per element (_combine_replicas)
    A single-GPU record passes through unchanged.
    """
    groups = {}
    for r in records:
        groups.setdefault((r.get("dp_rank", 0), r.get("pp_rank", 0)), []).append(r)
    replicas = {}  # dp_rank -> (stats, samples) of all layers
    for (dp, _), ranks in sorted(groups.items()):
        st, smp = _concat_tp(ranks, num_kv_heads)
        rs, rsmp = replicas.setdefault(dp, ({}, {}))
        assert not rs.keys() & st.keys(), f"layers on two pipeline stages: {sorted(rs.keys() & st.keys())[:3]}"
        rs.update(st)
        rsmp.update(smp)
    reps = [replicas[d] for d in sorted(replicas)]
    if len(reps) == 1:
        return reps[0]
    layers = reps[0][0].keys()
    assert all(r[0].keys() == layers for r in reps), "DP replicas recorded different layers"
    stats = {name: _combine_replicas([r[0][name] for r in reps]) for name in layers}
    samples = {name: {side: torch.cat([r[1][name][side] for r in reps], dim=0) for side in "kv"} for name in layers}
    return stats, samples


def _flat_mla(st):
    """One MLA layer's stats {"c": {...}, "kpe": {...}} as one flat dict ("c_absmax", ..., "tokens"), the
    form _combine_replicas reads."""
    out = {"tokens": st["c"]["tokens"]}
    for side, d in st.items():
        assert d["tokens"] == out["tokens"], "c and k_pe saw different tokens"
        out.update({f"{side}_{k}": v for k, v in d.items() if k != "tokens"})
    return out


def _unflat_mla(f):
    out = {}
    for k, v in f.items():
        if k != "tokens":
            side, stat = k.split("_", 1)
            out.setdefault(side, {"tokens": f["tokens"]})[stat] = v
    return out


def _replica_diff(a, b):
    """How far two records of the same tokens are apart: max |diff| of the extrema (they set the
    scales) and max relative diff of the channel sums (they set mu)."""
    fa, fb = _flat_mla(a), _flat_mla(b)
    if fa["tokens"] != fb["tokens"]:
        return float("inf"), float("inf")
    ext = max((fa[k].double() - fb[k].double()).abs().max().item() for k in fa if k != "tokens" and
              not k.endswith("_sum"))
    rel = max(((fa[k] - fb[k]).abs() / fa[k].abs().clamp(min=1e-12)).max().item() for k in fa
              if k.endswith("_sum"))
    return ext, rel


def merge_mla_ranks(records):
    """MLA calibration stats of every rank (mla.collect) -> one set for the whole model, plus a report.

    An MLA layer caches one latent row per token, shared by all heads (num_kv_heads = 1). vLLM computes
    it with replicated weights on every TP rank and each rank writes the whole row into its own cache,
    so the TP ranks of a stage record the same tokens and values: they are checked against TP rank 0
    and one copy is kept (concatenating them as for GQA kv heads would double the latent). PP stages
    are united by layer index, DP replicas combine per element like _combine_replicas, sampled rows
    are concatenated.
    """
    groups = {}
    for r in records:
        groups.setdefault((r.get("dp_rank", 0), r.get("pp_rank", 0)), []).append(r)
    report = {"tp_replicas": 0, "tp_max_abs_diff": 0.0, "tp_max_rel_sum_diff": 0.0}
    replicas = {}  # dp_rank -> (stats, samples)
    for (dp, _), ranks in sorted(groups.items()):
        ranks = sorted(ranks, key=lambda r: r.get("tp_rank", 0))
        base = ranks[0]
        for r in ranks[1:]:
            assert r["stats"].keys() == base["stats"].keys(), "TP ranks of one stage recorded different layers"
            for i in base["stats"]:
                ext, rel = _replica_diff(base["stats"][i], r["stats"][i])
                report["tp_max_abs_diff"] = max(report["tp_max_abs_diff"], ext)
                report["tp_max_rel_sum_diff"] = max(report["tp_max_rel_sum_diff"], rel)
            report["tp_replicas"] += 1
        rs, rsmp = replicas.setdefault(dp, ({}, {}))
        assert not rs.keys() & base["stats"].keys(), \
            f"layers on two pipeline stages: {sorted(rs.keys() & base['stats'].keys())[:3]}"
        rs.update(base["stats"])
        rsmp.update(base["samples"])
    reps = [replicas[d] for d in sorted(replicas)]
    report["dp_replicas"] = len(reps)
    if len(reps) == 1:
        return reps[0][0], reps[0][1], report
    layers = reps[0][0].keys()
    assert all(r[0].keys() == layers for r in reps), "DP replicas recorded different layers"
    stats = {i: _unflat_mla(_combine_replicas([_flat_mla(r[0][i]) for r in reps])) for i in layers}
    samples = {i: {side: torch.cat([r[1][i][side] for r in reps], dim=0) for side in reps[0][1][i]}
               for i in layers}
    return stats, samples, report


def for_layer(all_scales, name, tp_rank, tp_size, device):
    """This rank's slice of one layer's scales, on device."""
    return {k: shard(v, tp_rank, tp_size).to(device) for k, v in all_scales[name].items()}


def rope_pair_absmax(absmax, rotary_dim, style="neox"):
    """|K| max per channel -> a bound that holds at every RoPE position.

    RoPE rotates each channel pair (NeoX: (i, i + rotary_dim/2); GPT-J: (2i, 2i+1)) by an angle that
    grows with the position and keeps the pair's norm. sqrt(m_i^2 + m_j^2) bounds that norm (both
    maxima may come from different tokens, so it is at most sqrt(2) wider than needed) and so bounds
    both channels at any position, also positions the calibration never reached. Channels past
    rotary_dim (partial rotary) do not rotate and keep their own max.

    Computed in float64 and rounded once to float32: torch's float32 sqrt is not correctly rounded on
    every CPU (its AVX512 kernels differ in the last bit from AVX2), and the file should not depend on
    the host calibration ran on."""
    a = absmax.double()
    out = a.clone()
    m2 = a[..., :rotary_dim] ** 2
    if style == "neox":
        h = rotary_dim // 2
        pair = (m2[..., :h] + m2[..., h:]).sqrt()
        out[..., :rotary_dim] = torch.cat([pair, pair], -1)
    elif style == "gptj":
        pair = (m2[..., 0::2] + m2[..., 1::2]).sqrt()
        out[..., :rotary_dim] = pair.repeat_interleave(2, dim=-1)
    else:
        raise ValueError(style)
    return out.float()


def from_stats_rope_pair(st, rotary_dim, style="neox"):
    """One layer's per-channel scales whose K bound survives RoPE at any position (rope_pair_absmax).
    No smooth-K (no k_mu: the backend then subtracts zero): the mean smooth-K removes is measured in the
    rotated frame of short positions and points elsewhere at long ones. V is not rotated: per-channel max.
    Works on merged stats (merge_ranks), so TP / PP / DP calibration needs nothing extra."""
    return {"k_scale": quant.scale_from_absmax(rope_pair_absmax(st["k_absmax"], rotary_dim, style)),
            "v_scale": quant.scale_from_absmax(st["v_absmax"].float())}
