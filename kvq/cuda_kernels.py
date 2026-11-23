"""Python side of the CUDA kernels in kvq/cuda/int8_kv.cu and kvq/cuda/int8_prefill.cu (JIT-compiled on
first use).

Attention on the INT8 cache is split by query length:
  * requests with at most SHORT_Q query tokens (decode, spec-decode verification) run the INT8
    tensor-core decode kernel (implementation B);
  * longer ones (prefill, chunked prefill) run the prefill kernel straight on the INT8 pages
    (int8_prefill.cu: int8 QK, fp16 PV on the exact int8 V values). Its work list, the (request, row
    block) pairs of the long requests, comes from plan_long(), once per step for all layers.
    The earlier path stays the default on sm_90+ (and is KVQ_LONG=fa2 elsewhere): the long requests'
    pages are dequantized into a temporary bf16 paged cache that vLLM's FlashAttention reads.
The two kernels write disjoint rows of the output, so a mixed batch needs no reordering.

q_group: 0 quantizes q' = q * s_k with one scale per (token, q head); 32 with one per 32-channel group
(kvq.int8_ref q_gran "group32"), in the decode, Hopper and int8-QK prefill kernels alike.
"""
import os
from dataclasses import dataclass

import numpy as np
import torch

# q_len at or below this: decode kernel; above: prefill kernel. KVQ_SHORT_Q=1000000 puts every row on
# the decode kernel (teacher-forced NLL of the decode numerics; slow for long prompts).
SHORT_Q = int(os.environ.get("KVQ_SHORT_Q", 8))
HEAD_DIMS = (64, 80, 96, 128, 256)  # head sizes the kernels are instantiated for (int8_kv.cu: with_head_dim)

# Hopper: TMA + warp-specialized kernel (kvq/cuda/int8_sm90.cu) for the short queries. KVQ_SM90=0 keeps the
# sm_80 kernel; KVQ_SM90_CFG = variant + 10 * L2 promotion + 100 * waves (see int8_sm90.cu; variant 0: 4 consumer
# warps x 8 stages, 1: 8 x 16, 2: wgmma QK, 3: 0 capped at 3 CTAs per SM);
# KVQ_SM90_MINCH is the fewest 32-token chunks per split-KV segment.
SM90 = os.environ.get("KVQ_SM90", "1") == "1"
SM90_CFG = int(os.environ.get("KVQ_SM90_CFG", 100))   # variant 0, 128B L2 promotion, splits capped at one wave
SM90_MIN_CH = int(os.environ.get("KVQ_SM90_MINCH", 4))
# Below this many requests the sm_80 kernel stays: at batch <= 4 with <= 4k context the Hopper kernel's fixed
# per-CTA cost (barrier setup, producer hand-off, first TMA) made it 3-5 us slower (results/29-final5-h100);
# from batch 8 it was faster at 1k, 4k and 32k. The batch is fixed for a captured graph.
SM90_MIN_BATCH = int(os.environ.get("KVQ_SM90_MIN_BATCH", 8))
SM90_HEAD_DIMS = (64, 128)  # the Hopper kernel's instantiations; other head sizes keep the sm_80 kernel

# Long-query path: "int8" (prefill kernel on the INT8 pages) or "fa2" (dequantize + FlashAttention, FA3 on
# Hopper). Unset: "int8" below sm_90; on sm_90+ the prefill kernel (mma.sync, no wgmma) measured 1.7x slower
# than FA3 (results/28-h100), so the dequantize path stays there. Head sizes the prefill kernel is not
# instantiated for take "fa2" whatever the setting.
LONG_PATH = os.environ.get("KVQ_LONG")
PREFILL_HEAD_DIMS = (64, 128)


def long_path(head_dim=None):
    """The long-query path for this head size (None: the default for this GPU)."""
    path = LONG_PATH
    if path is None:
        path = "int8" if torch.cuda.get_device_capability()[0] < 9 else "fa2"
    if head_dim is not None and head_dim not in PREFILL_HEAD_DIMS:
        path = "fa2"
    return path


# Prefill kernel variant: QK on int8 ("i8") or fp16 ("f16") tensor cores; warps per CTA, m tiles per warp.
PREFILL_QK = os.environ.get("KVQ_PREFILL_QK", "i8")
PREFILL_NW = int(os.environ.get("KVQ_PREFILL_NW", 8))
PREFILL_MT = int(os.environ.get("KVQ_PREFILL_MT", 2))   # m tiles (16 rows) per warp

_EXT = None
_EXT90 = None
_PREFILL_EXT = {}


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        # The vLLM image presets 7 architectures for its own builds; compile only for this GPU.
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        src = os.path.join(os.path.dirname(__file__), "cuda", "int8_kv.cu")
        name = "kvq_int8_kv"
        if os.environ.get("KVQ_CUDA_SRC"):  # an earlier version of the kernels with the same interface (A/B runs)
            src, name = os.environ["KVQ_CUDA_SRC"], "kvq_int8_kv_alt"
        _EXT = load(name=name, sources=[src], extra_cuda_cflags=["-O3", "-lineinfo"], verbose=False)
    return _EXT


def ext_sm90():
    global _EXT90
    if _EXT90 is None:
        from torch.utils.cpp_extension import load

        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"  # wgmma needs the arch-specific target
        src = os.path.join(os.path.dirname(__file__), "cuda", "int8_sm90.cu")
        _EXT90 = load(name="kvq_int8_sm90", sources=[src], extra_cuda_cflags=["-O3", "-lineinfo"], verbose=False)
    return _EXT90


def use_sm90(device):
    return SM90 and torch.cuda.get_device_capability(device) == (9, 0)


def prefill_ext(alt=-1):
    """The prefill kernel extension; alt=k >= 0 loads the k-th file of KVQ_PREFILL_ALT_SRC (comma-separated
    earlier versions with the same interface) as another module, for A/B runs in one process."""
    if alt not in _PREFILL_EXT:
        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        src = os.path.join(os.path.dirname(__file__), "cuda", "int8_prefill.cu")
        name = "kvq_int8_prefill"
        if alt >= 0:
            src, name = os.environ["KVQ_PREFILL_ALT_SRC"].split(",")[alt], f"kvq_int8_prefill_alt{alt}"
        verbose = bool(os.environ.get("KVQ_PTXAS_V")) and alt < 0
        flags = ["-O3", "-lineinfo"] + (["-Xptxas=-v"] if verbose else [])
        _PREFILL_EXT[alt] = load(name=name, sources=[src], extra_cuda_cflags=flags, verbose=verbose)
    return _PREFILL_EXT[alt]


def quant_reshape_and_cache(key, value, key_cache, value_cache, slot_mapping, static):
    ext().quant_cache(key, value, key_cache, value_cache, slot_mapping, static["k_scale"], static["v_scale"],
                      static["k_mu"])


def quant_q(q, k_scale, group=None):
    return tuple(ext().quant_q(q, k_scale, group or q.shape[-1]))


def q_group_of(cfg):
    """The kernels' q_group argument for a kvq.int8_ref.Cfg."""
    if cfg.q_gran == "token_head":
        return 0
    assert cfg.q_gran == "group32", f"the CUDA kernels quantize q per row or per 32 channels, not {cfg.q_gran}"
    return 32


def decode_attention(q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, softmax_scale, static,
                     segm=None, max_query_len=1, q_group=0):
    """INT8 attention for the requests with at most SHORT_Q query tokens (others are skipped).
    max_query_len bounds the short queries' length (it sets the number of m tiles)."""
    so, sm, ss = segm if segm is not None else (None, None, None)
    if (use_sm90(q.device) and cu_seqlens_q.shape[0] - 1 >= SM90_MIN_BATCH
            and q.shape[-1] in SM90_HEAD_DIMS):
        ext_sm90().int8_decode_attention(q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table,
                                         static["k_scale"], static["v_scale"], softmax_scale, so, sm, ss,
                                         max_query_len, SHORT_Q, SM90_CFG, SM90_MIN_CH, q_group=q_group)
        return out
    # q_group only when set: earlier kernel files (KVQ_CUDA_SRC, A/B runs) do not take it
    kw = {"q_group": q_group} if q_group else {}
    ext().int8_decode_attention(q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, static["k_scale"],
                                static["v_scale"], softmax_scale, so, sm, ss, max_query_len, SHORT_Q, **kw)
    return out


@dataclass
class LongPlan:
    """The long-query requests of one step, built on the host in the metadata builder (exact query
    lengths; the sequence lengths may be upper bounds and only order the work). The GPU copies are made
    by the first layer's forward, on the forward stream.

    Prefill kernel: work(G, bm) lists the (request, row block of bm rows) pairs, heaviest first.
    KVQ_LONG=fa2: src_req / src_j / block_table describe the temporary bf16 cache instead."""
    q_lens: np.ndarray          # [num_reqs] query tokens per request
    seq_lens: np.ndarray        # [num_reqs] host-side sequence lengths (exact or upper bounds)
    has_short: bool             # any request left for the decode kernel
    block_size: int             # page size
    path: str = "int8"          # long-query path: "int8" (prefill kernel) or "fa2" (dequantize + FlashAttention)
    src_req: np.ndarray = None  # fa2 path: [P] request of temporary page p
    src_j: np.ndarray = None    # fa2 path: [P] page index of temporary page p inside that request
    block_table: np.ndarray = None  # fa2 path: [num_reqs, max_pages] into the temporary cache
    max_seqlen_k: int = 0       # fa2 path: from the host-side upper bound
    _gpu: tuple = None
    _work: dict = None

    def gpu(self, device):
        if self._gpu is None:
            self._gpu = tuple(torch.from_numpy(a).to(device) for a in (self.src_req, self.src_j, self.block_table))
        return self._gpu

    def work(self, G, bm, device):
        """[n, 2] int32 (request, row block) of the long requests on the GPU, cached per (G, bm). Blocks
        that see more keys (later rows of longer sequences) come first, so the tail of the grid is short."""
        if self._work is None:
            self._work = {}
        key = (G, bm)
        if key not in self._work:
            reqs = np.nonzero(self.q_lens > SHORT_Q)[0]
            nblk = -(-(self.q_lens[reqs] * G) // bm)
            req = np.repeat(reqs, nblk)
            mb = np.arange(int(nblk.sum())) - np.repeat(np.cumsum(nblk) - nblk, nblk)
            ql = self.q_lens[req]
            t_last = np.minimum(ql - 1, (mb * bm + bm - 1) // G)
            keys = self.seq_lens[req] - ql + 1 + t_last
            order = np.argsort(-keys, kind="stable")
            w = torch.from_numpy(np.ascontiguousarray(np.stack([req[order], mb[order]], 1).astype(np.int32)))
            if torch.device(device).type == "cuda":  # pinned + async: no host wait for the queued layers
                w = w.pin_memory().to(device, non_blocking=True)
            self._work[key] = w
        return self._work[key]


def plan_long(query_start_loc_cpu, seq_lens_cpu, block_size, head_dim=None):
    """The step's long-query requests, or None when no request has more than SHORT_Q query tokens.
    Runs on the host (vLLM's CPU copies), so only outside full CUDA graphs. head_dim picks the long-query
    path (long_path)."""
    qsl = np.asarray(query_start_loc_cpu, dtype=np.int64)
    num_reqs = len(qsl) - 1
    q_lens = np.diff(qsl)
    long = q_lens > SHORT_Q
    if not long.any():
        return None
    seq = np.asarray(seq_lens_cpu, dtype=np.int64)[:num_reqs]
    plan = LongPlan(q_lens=q_lens, seq_lens=seq, has_short=bool((q_lens[~long] > 0).any()), block_size=block_size,
                    path=long_path(head_dim))
    if plan.path == "fa2":
        pages = np.where(long, -(-seq // block_size), 0)
        off = np.cumsum(pages) - pages
        total = int(pages.sum())
        plan.src_req = np.repeat(np.arange(num_reqs), pages).astype(np.int32)
        plan.src_j = (np.arange(total) - np.repeat(off, pages)).astype(np.int32)
        # FlashAttention looks up a page for every row of a KV tile (up to 256 tokens), also past the last
        # key of the request (those loads are masked, the page-table reads are not): keep the table at least
        # one tile wider than the longest request; the extra entries point at temporary page 0.
        bt = np.zeros((num_reqs, int(pages.max()) + -(-256 // block_size)), dtype=np.int32)
        bt[plan.src_req, plan.src_j] = np.arange(total)
        plan.block_table, plan.max_seqlen_k = bt, int(seq[long].max())
    return plan


def per_channel_scales(static, head_dim):
    """[Hkv, D] K and V scales for the prefill kernel (per-head scales broadcast), cached in `static`."""
    if "k_scale_pc" not in static:
        static["k_scale_pc"] = static["k_scale"].float().expand(-1, head_dim).contiguous()
        static["v_scale_pc"] = static["v_scale"].float().expand(-1, head_dim).contiguous()
    return static["k_scale_pc"], static["v_scale_pc"]


def prefill_attention(q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, plan, softmax_scale, static,
                      qk=None, nw=None, mt=None, alt=-1, q_group=0):
    """The long requests of the batch on the prefill kernel (rows of short requests are not touched).
    The fp16-QK variant keeps q in fp16, so q_group only applies to int8 QK."""
    qk, nw, mt = qk or PREFILL_QK, nw or PREFILL_NW, mt or PREFILL_MT
    G = q.shape[1] // k_cache.shape[2]
    work = plan.work(G, 16 * nw * mt, q.device)
    ks, vs = per_channel_scales(static, q.shape[-1])
    # q_group only when set: earlier kernel files (KVQ_PREFILL_ALT_SRC, A/B runs) do not take it
    kw = {"q_group": q_group} if q_group and qk == "i8" else {}
    prefill_ext(alt).int8_prefill_attention(q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, work, ks,
                                            vs, softmax_scale, SHORT_Q, qk == "i8", nw, mt, **kw)
    return out


def long_attention(q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, max_query_len, plan, softmax_scale,
                   static):
    """KVQ_LONG=fa2: dequantize the long requests' pages, then FlashAttention over the whole batch (short
    requests read a few keys of temporary page 0 there and are overwritten by decode_attention afterwards)."""
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func, get_flash_attn_version

    bs, h, d = k_cache.shape[1:]
    assert bs == plan.block_size, (bs, plan.block_size)
    src_req, src_j, tmp_bt = plan.gpu(q.device)
    # Exact key counts: the request's length for long queries. Short requests read as many keys as query
    # tokens from temporary page 0 (their output is overwritten by the INT8 kernel); zero keys would be
    # cheaper, but FlashAttention-2 writes out of bounds for such rows.
    q_lens = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
    seqused_k = torch.where(q_lens > SHORT_Q, seq_lens[:q_lens.shape[0]], q_lens).to(torch.int32)
    kt = torch.empty(src_req.shape[0], bs, h, d, dtype=q.dtype, device=q.device)
    vt = torch.empty_like(kt)
    ext().dequant_pages(k_cache, v_cache, kt, vt, block_table, src_req, src_j, static["k_scale"], static["v_scale"])
    if os.environ.get("KVQ_DEBUG_DUMP"):  # metadata of the last FlashAttention call, for an offline replay
        torch.save({"cu_seqlens_q": cu_seqlens_q.cpu(), "seqused_k": seqused_k.cpu(), "block_table": tmp_bt.cpu(),
                    "max_seqlen_q": max_query_len, "max_seqlen_k": plan.max_seqlen_k, "q_shape": tuple(q.shape),
                    "q_stride": q.stride(), "out_shape": tuple(out.shape), "out_stride": out.stride(),
                    "kt_shape": tuple(kt.shape)}, os.environ["KVQ_DEBUG_DUMP"])
    flash_attn_varlen_func(q=q, k=kt, v=vt, out=out, cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_query_len,
                           seqused_k=seqused_k, max_seqlen_k=plan.max_seqlen_k, softmax_scale=softmax_scale,
                           causal=True, block_table=tmp_bt, fa_version=get_flash_attn_version())
    return out


def check_inputs(q, k_cache, cu_seqlens_q, seq_lens, block_table, plan):
    """KVQ_DEBUG=1: host-side bounds checks of one batch before the kernels run (syncs the GPU;
    skipped while a CUDA graph is being captured)."""
    if torch.cuda.is_current_stream_capturing():
        return
    cu, sl, bt = cu_seqlens_q.cpu().long(), seq_lens.cpu().long(), block_table.cpu().long()
    nb, bs = k_cache.shape[:2]
    n = cu.numel() - 1
    q_lens = cu[1:] - cu[:-1]
    errs = []
    if int(cu[-1]) > q.shape[0]:
        errs.append(f"cu_seqlens_q[-1] {int(cu[-1])} > {q.shape[0]} query rows")
    if sl.numel() < n or bt.shape[0] < n:
        errs.append(f"seq_lens {sl.numel()} / block_table {tuple(bt.shape)} rows < {n} requests")
    for r in torch.nonzero(q_lens > 0).flatten().tolist():
        L, ql = int(sl[r]), int(q_lens[r])
        pages = -(-L // bs)
        if L < ql:
            errs.append(f"req {r}: seq_len {L} < q_len {ql}")
        if pages > bt.shape[1]:
            errs.append(f"req {r}: {pages} pages > block_table width {bt.shape[1]}")
        elif pages and (int(bt[r, :pages].min()) < 0 or int(bt[r, :pages].max()) >= nb):
            errs.append(f"req {r} (q_len {ql}, seq_len {L}): page ids {bt[r, :pages].tolist()[:8]}... outside [0, {nb})")
    if plan is not None and plan.src_req is not None:
        src_req, src_j = torch.from_numpy(plan.src_req).long(), torch.from_numpy(plan.src_j).long()
        sp = bt[src_req, src_j]
        if sp.numel() and (int(sp.min()) < 0 or int(sp.max()) >= nb):
            errs.append(f"pages to dequantize outside [0, {nb})")
        copied = torch.bincount(src_req, minlength=n)[:n]       # temporary pages per request
        short_cover = torch.nonzero((q_lens > SHORT_Q) & (copied * bs < sl[:n])).flatten().tolist()
        if short_cover:
            r = short_cover[0]
            errs.append(f"{len(short_cover)} long requests with fewer copied pages than keys, e.g. req {r}: "
                        f"{int(copied[r])} pages for {int(sl[r])} keys")
    if errs:
        raise RuntimeError("kvq input check: " + "; ".join(errs[:8]))


def paged_attention(q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, max_query_len, softmax_scale,
                    static, plan=None, segm=None, q_group=0):
    """Both paths for one batch, as the backend runs them (plan from plan_long, None if all short)."""
    if os.environ.get("KVQ_DEBUG") == "1":
        check_inputs(q, k_cache, cu_seqlens_q, seq_lens, block_table, plan)
    if plan is not None:
        if plan.path == "fa2":
            long_attention(q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, max_query_len, plan,
                           softmax_scale, static)
        else:
            prefill_attention(q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, plan, softmax_scale,
                              static, q_group=q_group)
    if plan is None or plan.has_short:
        decode_attention(q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, softmax_scale, static,
                         segm, max_query_len, q_group)
    return out
