"""Offline data parallelism: one vLLM engine per DP rank, each in its own process.

Coordinated (MoE with expert parallelism): as vLLM's examples/features/data_parallel/
data_parallel_offline.py, the ranks find each other through the VLLM_DP_* variables and form the
MoE all-to-all group; a rank without requests runs dummy batches (whose KV slots are padding).
Independent (dense models, which vLLM's offline DP refuses): separate engines on their own GPUs.
Either way every rank serves its own requests and keeps its own KV cache.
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


def _child(fn, rank, size, port, gpus, out, args):
    if port is None:  # independent engine on its own GPUs
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(rank * gpus + i) for i in range(gpus))
    else:
        os.environ.update({"VLLM_DP_RANK": str(rank), "VLLM_DP_RANK_LOCAL": str(rank), "VLLM_DP_SIZE": str(size),
                           "VLLM_DP_MASTER_IP": "127.0.0.1", "VLLM_DP_MASTER_PORT": str(port)})
    torch.save(fn(rank, size, *args), out)


def run(fn, dp_size, *args, coordinated=True, gpus_per_rank=1):
    """fn(dp_rank, dp_size, *args) in dp_size processes (each builds its own LLM); results in rank order.
    coordinated: vLLM's DP group (needed for expert parallelism); otherwise independent engines, rank r
    on GPUs [r * gpus_per_rank, (r + 1) * gpus_per_rank)."""
    from vllm.utils.network_utils import get_open_port

    port = get_open_port() if coordinated else None
    tmp = tempfile.mkdtemp(prefix="kvq_dp_")
    outs = [os.path.join(tmp, f"rank{r}.pt") for r in range(dp_size)]
    ctx = mp.get_context("fork")  # like vLLM's example; the parent has not touched CUDA
    procs = [ctx.Process(target=_child, args=(fn, r, dp_size, port, gpus_per_rank, outs[r], args))
             for r in range(dp_size)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    codes = [p.exitcode for p in procs]
    if any(codes):
        raise RuntimeError(f"DP ranks exited with {codes}")
    return [torch.load(o, weights_only=False) for o in outs]
