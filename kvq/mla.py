"""Advanced item: INT8 KV for MLA (DeepSeek-V2-Lite), analysis and an end-to-end check.

An MLA layer caches one latent row per token: c = kv_c_normed (kv_lora_rank = 512) and
k_pe (64 RoPE dims). With the up-projections absorbed, decode is
    scores_t = (q_lat . c_t + q_pe . kpe_t) * scale      q_lat = q_nope @ W_UK  [512]
    o_lat    = sum_t p_t c_t                             then o = o_lat @ W_UV
so the same c is both "K" (contracted over its 512 channels) and "V" (contracted over
tokens). For a per-channel static scale s_c[512]:
  * QK role: s_c lies on the contracted dim -> fold into q_lat (as for GQA K).
  * PV role: s_c is constant over tokens -> multiply o_lat by s_c afterwards.
  * smooth (c - mu): softmax ignores q_lat . mu, but the PV role does not:
    sum_t p_t (c_t - mu) = o_lat - mu, so mu must be added back to o_lat. One extra
    512-vector add per output row, or fold mu @ W_UV into a bias.
k_pe carries RoPE (position dependent); it can stay bf16 (64 of 576 channels).

Hooks (installed by the plugin with KVQ_MLA=capture|fakequant):
  capture    per-layer stats of c / k_pe and one decode dump (q_lat, q_pe, used pages, output)
  fakequant  quantize-dequantize c (and k_pe with KVQ_MLA_ROPE=1) with static scales right
             before vLLM writes its bf16 cache: exactly what an INT8 latent cache would store.
"""
import os
import re

import torch

from kvq import quant

STATE = {"order": {}, "stats": {}, "samples": {}, "dumps": {}}
L_RANK = 512
MAX_SAMPLES = int(os.environ.get("KVQ_CAPTURE_MAX_TOKENS", "8192"))
DUMP_AT = int(os.environ.get("KVQ_DUMP_AT_SEQLEN", "600"))
DUMP_LAYERS = {int(x) for x in os.environ.get("KVQ_DUMP_LAYERS", "0,13,26").split(",") if x}


def _layer(impl):
    """Global layer index of an MLA impl. install() tags each impl with the index in its layer's name
    (model.layers.<i>...), which stays right under pipeline parallelism, where a stage holds a slice
    of the layers; untagged impls (hooks not installed by the plugin) are numbered by first call."""
    i = getattr(impl, "_kvq_layer", None)
    return i if i is not None else STATE["order"].setdefault(id(impl), len(STATE["order"]))


def layer_index(name):
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def _record(i, c, kpe):
    if c.shape[0] == 0:  # nothing written (all slots padding, e.g. a dummy batch)
        return
    for side, x in (("c", c), ("kpe", kpe)):
        xf = x.float()
        new = {"absmax": xf.abs().amax(0), "max": xf.amax(0), "min": xf.amin(0), "sum": xf.double().sum(0)}
        st = STATE["stats"].setdefault(i, {})
        if side not in st:
            st[side] = {**new, "tokens": 0}
        else:
            s = st[side]
            torch.maximum(s["absmax"], new["absmax"], out=s["absmax"])
            torch.maximum(s["max"], new["max"], out=s["max"])
            torch.minimum(s["min"], new["min"], out=s["min"])
            s["sum"] += new["sum"]
        st[side]["tokens"] += x.shape[0]
    smp = STATE["samples"].setdefault(i, {"c": [], "kpe": [], "n": 0})
    if smp["n"] < MAX_SAMPLES:
        smp["c"].append(c.to(torch.float16).cpu())
        smp["kpe"].append(kpe.to(torch.float16).cpu())
        smp["n"] += c.shape[0]


def load_static(path, device="cuda"):
    from safetensors.torch import load_file

    out = {}
    for k, t in load_file(path, device=device).items():
        i, field = k.split("|")
        out.setdefault(int(i), {})[field] = t
    return out


def install():
    from vllm.v1.attention.backend import MLAAttentionImpl
    from vllm.v1.attention.backends.mla.triton_mla import TritonMLAImpl

    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    orig_init = MLAAttention.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.impl._kvq_layer = layer_index(self.layer_name)

    MLAAttention.__init__ = __init__

    mode = os.environ["KVQ_MLA"]
    orig_update = MLAAttentionImpl.do_kv_cache_update
    # The plugin runs before a worker picks its GPU ("cuda" would be cuda:0 on every TP rank), so the
    # scales are read to the CPU here and copied once to each device the latent shows up on.
    static_cpu = load_static(os.environ["KVQ_MLA_SCALES"], "cpu") if mode == "fakequant" else None
    static_on = {}

    def static_for(device):
        if device not in static_on:
            static_on[device] = {i: {k: v.to(device) for k, v in d.items()} for i, d in static_cpu.items()}
        return static_on[device]
    rope_too = os.environ.get("KVQ_MLA_ROPE") == "1"

    def do_kv_cache_update(self, kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale):
        n = slot_mapping.flatten().shape[0]
        i = _layer(self)
        if mode == "capture" and kv_cache.numel():
            valid = slot_mapping.flatten() >= 0
            _record(i, kv_c_normed[:n][valid], k_pe[:n].reshape(n, -1)[valid])
        if mode == "fakequant" and kv_cache.numel():
            st = static_for(kv_c_normed.device)[i]
            c = kv_c_normed.float() - st["c_mu"]
            kv_c_normed = (quant.dequantize(quant.quantize(c, st["c_scale"]), st["c_scale"]) + st["c_mu"]).to(
                kv_c_normed.dtype)
            if rope_too:
                shp = k_pe.shape
                kp = k_pe.reshape(shp[0], -1).float()
                k_pe = quant.dequantize(quant.quantize(kp, st["kpe_scale"]), st["kpe_scale"]).to(k_pe.dtype).view(shp)
        return orig_update(self, kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale)

    MLAAttentionImpl.do_kv_cache_update = do_kv_cache_update

    if mode == "capture":
        orig_mqa = TritonMLAImpl.forward_mqa

        def forward_mqa(self, q, kv_cache, attn_metadata, layer):
            o, lse = orig_mqa(self, q, kv_cache, attn_metadata, layer)
            i = _layer(self)
            dec = attn_metadata.decode
            if (i in DUMP_LAYERS and i not in STATE["dumps"] and isinstance(q, tuple)
                    and int(dec.seq_lens.max()) >= DUMP_AT and q[0].shape[0] == dec.seq_lens.shape[0]):
                bs = kv_cache.shape[1]
                pages = (dec.seq_lens + bs - 1) // bs
                used = torch.cat([dec.block_table[b, : pages[b]] for b in range(pages.shape[0])])
                remap = torch.zeros(int(dec.block_table.max()) + 1, dtype=torch.int32, device=used.device)
                remap[used] = torch.arange(used.numel(), dtype=torch.int32, device=used.device)
                bt = torch.zeros_like(dec.block_table)
                for b in range(pages.shape[0]):
                    bt[b, : pages[b]] = remap[dec.block_table[b, : pages[b]]]
                STATE["dumps"][i] = {"q_lat": q[0].cpu(), "q_pe": q[1].cpu(), "cache": kv_cache[used].cpu(),
                                     "block_table": bt.cpu(), "seq_lens": dec.seq_lens.cpu(), "o": o.cpu(),
                                     "scale": torch.tensor(self.scale)}
            return o, lse

        TritonMLAImpl.forward_mqa = forward_mqa


def collect(worker=None):
    """This rank's stats, sampled rows and dumps, keyed by global layer index, plus its place in
    TP x PP x DP. Under TP every rank writes the whole latent (MLA has one shared "kv head"), so the TP
    ranks of a stage record the same thing; scales.merge_mla_ranks keeps one copy."""
    from kvq.capture import rank_info

    return {**snapshot(), **rank_info(worker)}


def snapshot():
    out = {"stats": {}, "samples": {}, "dumps": STATE["dumps"]}
    for i, st in STATE["stats"].items():
        out["stats"][i] = {side: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()}
                           for side, d in st.items()}
    for i, s in STATE["samples"].items():
        out["samples"][i] = {"c": torch.cat(s["c"]), "kpe": torch.cat(s["kpe"])}
    return out


def static_scales(stats, smooth):
    """Static per-channel scales of the latent c (plain: mu = 0; smooth: asymmetric around the channel
    mean) and of k_pe, as {"<layer>|c_scale" / "|c_mu" / "|kpe_scale": tensor} for load_static()."""
    out = {}
    for i, st in stats.items():
        c = st["c"]
        mu = (c["sum"] / c["tokens"]).float() if smooth else torch.zeros_like(c["absmax"])
        amax = torch.maximum(c["max"] - mu, mu - c["min"]) if smooth else c["absmax"]
        out[f"{i}|c_scale"] = quant.scale_from_absmax(amax)
        out[f"{i}|c_mu"] = mu
        out[f"{i}|kpe_scale"] = quant.scale_from_absmax(st["kpe"]["absmax"])
    return {k: v.contiguous().float() for k, v in out.items()}


def rope_pair_absmax(absmax, layout="interleaved"):
    """Per-channel absmax of the RoPE part (k_pe) -> one absmax per rotation pair, sqrt(m_a^2 + m_b^2), on
    both channels of the pair. RoPE rotates each pair by an angle that grows with the position, so a
    channel can reach the whole pair norm at positions calibration never saw (with DeepSeek's YaRN the
    slow pairs barely turn within a few thousand tokens); the pair norm itself does not change.
    DeepSeek-V2/V3 in vLLM rotate k_pe interleaved (is_neox_style=False): pairs (2i, 2i+1); "neox" pairs
    (i, i + d/2)."""
    d = absmax.shape[-1]
    if layout == "interleaved":
        m = absmax.reshape(*absmax.shape[:-1], d // 2, 2)
        return m.norm(dim=-1, keepdim=True).expand_as(m).reshape(absmax.shape)
    a, b = absmax[..., : d // 2], absmax[..., d // 2:]
    n = torch.sqrt(a * a + b * b)
    return torch.cat([n, n], dim=-1)


def with_rope_pair_scales(static, layout="interleaved"):
    """A copy of static_scales() output whose kpe_scale follows rope_pair_absmax (c untouched)."""
    out = dict(static)
    for k, v in static.items():
        if k.endswith("|kpe_scale"):
            out[k] = quant.scale_from_absmax(rope_pair_absmax(v * quant.QMAX, layout)).contiguous().float()
    return out


# ----------------------------------------------------------------------------------------
# Reference MLA decode on a paged latent cache, bf16 and INT8 (implementations A / B).
# ----------------------------------------------------------------------------------------

def gather(cache, block_table, seq_len, b):
    bs = cache.shape[1]
    pages = (seq_len + bs - 1) // bs
    return cache[block_table[b, :pages].long()].flatten(0, 1)[:seq_len]   # [T, 576]


def decode_ref(q_lat, q_pe, cache, block_table, seq_lens, scale, cfg=None, static=None):
    """q_lat [B, N, 512], q_pe [B, N, 64]; returns o_lat [B, N, 512] (fp32).

    cfg None: bf16 reference. cfg dict: {"impl": "A"|"B", "smooth": bool, "rope_int8": bool}
    with static scales c_scale [512], c_mu [512], kpe_scale [64] from calibration.
    """
    outs = []
    for b in range(q_lat.shape[0]):
        kv = gather(cache, block_table, int(seq_lens[b]), b).float()
        c, kpe = kv[:, :L_RANK], kv[:, L_RANK:]
        ql, qp = q_lat[b].float(), q_pe[b].float()                       # [N, 512], [N, 64]
        if cfg is None:
            p = torch.softmax((ql @ c.T + qp @ kpe.T) * scale, -1)
            outs.append(p @ c)
            continue
        mu = static["c_mu"] if cfg["smooth"] else torch.zeros_like(static["c_mu"])
        sc = static["c_scale"]
        c_i8 = quant.quantize(c - mu, sc)
        kpe_q = quant.dequantize(quant.quantize(kpe, static["kpe_scale"]), static["kpe_scale"]) \
            if cfg["rope_int8"] else kpe
        if cfg["impl"] == "A":
            cd = quant.dequantize(c_i8, sc) + mu
            p = torch.softmax((ql @ cd.T + qp @ kpe_q.T) * scale, -1)
            outs.append(p @ cd)
            continue
        # B: QK on INT8 with s_c folded into q_lat (mu drops out of softmax), rope part in fp32.
        qf = ql * sc
        qs = quant.scale_from_absmax(qf.abs().amax(-1, keepdim=True))
        s_lat = (quant.quantize(qf, qs).double() @ c_i8.double().T).float() * qs
        s = (s_lat + qp @ kpe_q.T) * scale
        e = torch.exp(s - s.amax(-1, keepdim=True))
        # P per 64-key tile, INT8 PV, then s_c on the 512 output channels and + mu (PV role).
        T = e.shape[-1]
        t = torch.nn.functional.pad(e, (0, (-T) % 64)).unflatten(-1, (-1, 64))
        ps = (t.amax(-1, keepdim=True) / quant.QMAX).clamp(min=1e-30)
        e_hat = (torch.round(t / ps) * ps).flatten(-2)[..., :T]
        o = (e_hat.double() @ c_i8.double()).float() / e_hat.sum(-1, keepdim=True)
        outs.append(o * sc + mu)
    return torch.stack(outs)
