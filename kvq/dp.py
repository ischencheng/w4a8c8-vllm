"""Offline data parallelism: one vLLM engine per DP rank, each in its own process, as in vLLM's
examples/features/data_parallel/data_parallel_offline.py. The ranks find each other through the
VLLM_DP_* variables; with expert parallelism they also form the MoE all-to-all group, and a rank
without requests runs dummy batches (whose KV slots are padding).
"""
import multiprocessing as mp
import os
import tempfile

import torch


def shard(items, rank, size):
    """Contiguous share of rank, so the shards concatenated in rank order give back the items."""
    n, extra = divmod(len(items), size)
    start = rank * n + min(rank, extra)
    return items[start:start + n + (rank < extra)]


def _child(fn, rank, size, port, out, args):
    os.environ.update({"VLLM_DP_RANK": str(rank), "VLLM_DP_RANK_LOCAL": str(rank), "VLLM_DP_SIZE": str(size),
                       "VLLM_DP_MASTER_IP": "127.0.0.1", "VLLM_DP_MASTER_PORT": str(port)})
    torch.save(fn(rank, size, *args), out)


def run(fn, dp_size, *args):
    """fn(dp_rank, dp_size, *args) in dp_size processes (each builds its own LLM); results in rank order."""
    from vllm.utils.network_utils import get_open_port

    port = get_open_port()
    tmp = tempfile.mkdtemp(prefix="kvq_dp_")
    outs = [os.path.join(tmp, f"rank{r}.pt") for r in range(dp_size)]
    ctx = mp.get_context("fork")  # like vLLM's example; the parent has not touched CUDA
    procs = [ctx.Process(target=_child, args=(fn, r, dp_size, port, outs[r], args)) for r in range(dp_size)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    codes = [p.exitcode for p in procs]
    if any(codes):
        raise RuntimeError(f"DP ranks exited with {codes}")
    return [torch.load(o, weights_only=False) for o in outs]
