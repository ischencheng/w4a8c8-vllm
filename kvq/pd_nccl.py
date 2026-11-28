"""A small vLLM KV connector that moves each prompt's KV pages from a prefill instance to a decode
instance over NCCL (GPU to GPU), for the PD experiment.

vLLM 0.32 no longer ships an NCCL connector (P2pNcclConnector is gone), and the ones it has
(NIXL/UCX, Mooncake) need RDMA/network stacks that the test container's gVisor sandbox lacks; NCCL itself
works there. Run the two instances as separate processes on two GPUs of one container, each
seeing both GPUs (CUDA_VISIBLE_DEVICES=0,1 for the producer, 1,0 for the consumer) so NCCL can
pick P2P/NVLink:

  kv_transfer_config = {"kv_connector": "NcclPdConnector", "kv_connector_module_path": "kvq.pd_nccl",
                        "kv_role": "kv_producer" | "kv_consumer",
                        "kv_connector_extra_config": {"port": 29611, "stats": "<path>.jsonl"}}

Producer (prefill instance, max_tokens=1): every attention layer gathers the new request's
pages (save_kv_layer); after the forward (wait_for_save) the layers are stacked into one
contiguous buffer per request and handed to a sender thread, which waits for the compute,
sends a small header over the TCP store and the buffer with ncclSend.
Consumer (decode instance): a receiver thread takes each header, posts ncclRecv into a fresh
GPU buffer on its own stream and files it under the prompt's hash. The scheduler answers
"not known yet" (None) for a request whose KV has not arrived, so it waits without blocking
other requests; once it has, the first (n_prompt - 1) // block_size * block_size tokens count
as external and start_load_kv copies them from the buffer into the request's pages and frees the
buffer (the rest of the prompt is computed locally, as with vLLM's ExampleConnector; a request
preempted later recomputes its prompt).

The pages are copied as they are: for the static INT8 cache that is int8 data whose scales are
static and loaded from the same KVQ_SCALES file on both sides, so no scale travels with the KV.
Scheduler and worker share module state, so this needs the in-process executor (TP = 1).
"""
import hashlib
import json
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.logger import init_logger

logger = init_logger("vllm.kvq.pd_nccl")

# Consumer side, shared by the receiver thread, the worker connector and the scheduler connector.
_RECEIVED: dict[str, tuple[torch.Tensor, torch.cuda.Event, dict]] = {}
_LOCK = threading.Lock()
_WORKER_READY = threading.Event()
_LOADED: set[str] = set()  # loaded once and freed: a preempted request recomputes its prompt
WAIT_LIMIT_S = 900.0  # a request whose KV never arrives is prefilled locally after this
# KVQ_PD_CHECKSUM=1 (debug, adds syncs): the producer logs a checksum of each request's gathered pages, the consumer
# one of the same pages read back from its own cache after loading them, so scripts/pd_nccl.py --role check can
# confirm gather + transfer + scatter end to end.
CHECKSUM = os.environ.get("KVQ_PD_CHECKSUM") == "1"


def checksum(t: torch.Tensor) -> int:
    """Position-weighted sum of the raw bytes: a byte moved to another place changes it, unlike a plain sum."""
    b = t.contiguous().view(torch.uint8).flatten().to(torch.int64)
    w = torch.arange(b.numel(), device=b.device, dtype=torch.int64) % 65521 + 1
    return int((b * w).sum().item())


def prompt_key(token_ids) -> str:
    return hashlib.sha1(np.asarray(list(token_ids), dtype=np.int64).tobytes()).hexdigest()


def n_external(n_prompt: int, block_size: int) -> int:
    return max(n_prompt - 1, 0) // block_size * block_size


@dataclass
class _Req:
    key: str
    n: int
    block_ids: list[int]
    store: bool


@dataclass
class NcclPdMetadata(KVConnectorMetadata):
    reqs: list[_Req] = field(default_factory=list)


def _slots(block_ids, n, block_size, device):
    pos = torch.arange(n)
    blk = torch.tensor(block_ids, dtype=torch.long)[pos // block_size]
    return blk.to(device, non_blocking=True), (pos % block_size).to(device, non_blocking=True)


class NcclPdConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config, role: KVConnectorRole, kv_cache_config=None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        tc = self._kv_transfer_config
        self._bs = vllm_config.cache_config.block_size
        self._producer = tc.kv_role == "kv_producer"
        self._host = tc.get_from_extra_config("host", "127.0.0.1")
        self._port = int(tc.get_from_extra_config("port", 29611))
        self._stats_path = tc.get_from_extra_config("stats", "")
        # scheduler side
        self._need_load: dict[str, _Req] = {}
        self._keys: dict[str, str] = {}
        self._first_seen: dict[str, float] = {}
        self.missed = 0
        # worker side
        self._layers: list[str] = []
        self._pending: dict[str, dict[str, torch.Tensor]] = {}
        if role == KVConnectorRole.SCHEDULER and not self._producer:
            # The worker connector (same process) must exist, or no KV would ever be found.
            assert _WORKER_READY.wait(timeout=600), "NcclPdConnector needs the in-process executor (TP=1)"

    # ---------------- worker side ----------------
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
        from vllm.distributed.utils import StatelessProcessGroup

        self._layers = list(kv_caches)
        self._device = next(iter(kv_caches.values())).device
        rank = 0 if self._producer else 1
        self._group = StatelessProcessGroup.create(self._host, self._port, rank, 2, store_timeout=3600)
        self._comm = PyNcclCommunicator(self._group, device=self._device)
        # ncclSend/Recv set up their P2P connection on first use; do it here, not in the first request.
        probe = torch.zeros(1024, dtype=torch.uint8, device=self._device)
        if self._producer:
            self._comm.send(probe, dst=1)
        else:
            self._comm.recv(probe, src=0)
        torch.cuda.synchronize(self._device)
        self._stats = open(self._stats_path, "a", buffering=1) if self._stats_path else None
        logger.info("NcclPdConnector %s ready on %s, %d layers", "producer" if self._producer else "consumer",
                    self._device, len(self._layers))
        if self._producer:
            self._q: queue.Queue = queue.Queue()
            threading.Thread(target=self._send_loop, daemon=True).start()
        else:
            threading.Thread(target=self._recv_loop, daemon=True).start()
            _WORKER_READY.set()

    def _log(self, **row):
        if self._stats is not None:
            self._stats.write(json.dumps(row) + "\n")

    def _send_loop(self):
        torch.cuda.set_device(self._device)
        stream = torch.cuda.Stream()
        while True:
            key, buf, ready, n = self._q.get()
            ready.synchronize()  # the pages are gathered; the receiver only spins once data can flow
            if CHECKSUM:
                self._log(role="sent_checksum", key=key, n=n, checksum=checksum(buf))
            t_host = time.time()
            self._group.send_obj({"key": key, "shape": list(buf.shape), "dtype": str(buf.dtype).split(".")[-1],
                                  "n": n}, dst=1)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(stream):
                start.record(stream)
                self._comm.send(buf, dst=1, stream=stream)
                end.record(stream)
            end.synchronize()
            self._log(role="send", n=n, bytes=buf.numel() * buf.element_size(), ms=start.elapsed_time(end),
                      wall_ms=1e3 * (time.time() - t_host), t=time.time())
            del buf
            self._q.task_done()

    def _recv_loop(self):
        torch.cuda.set_device(self._device)
        stream = torch.cuda.Stream()
        while True:
            try:
                meta = self._group.recv_obj(src=0)
            except Exception as e:
                if "timeout" in str(e).lower() or "timed out" in str(e).lower():
                    continue  # the producer is idle
                logger.info("NcclPdConnector: producer's store is gone (%s), receiver stops", type(e).__name__)
                return
            if meta is None:
                return
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(stream):
                buf = torch.empty(meta["shape"], dtype=getattr(torch, meta["dtype"]), device=self._device)
                start.record(stream)
                self._comm.recv(buf, src=0, stream=stream)
                end.record(stream)
            with _LOCK:
                _RECEIVED[meta["key"]] = (buf, end, meta)
            end.synchronize()
            self._log(role="recv", n=meta["n"], bytes=buf.numel() * buf.element_size(), ms=start.elapsed_time(end),
                      t=time.time())

    def start_load_kv(self, forward_context, **kwargs: Any) -> None:
        md = self._get_connector_metadata()
        assert isinstance(md, NcclPdMetadata)
        cur = torch.cuda.current_stream()
        for r in md.reqs:
            if r.store:
                continue
            with _LOCK:
                buf, ev, _ = _RECEIVED.pop(r.key)
                _LOADED.add(r.key)
            cur.wait_event(ev)
            buf.record_stream(cur)  # freed below; the copies on this stream must finish first
            blk, off = _slots(r.block_ids, r.n, self._bs, self._device)
            for i, name in enumerate(self._layers):
                kv = forward_context.no_compile_layers[name].kv_cache
                kv[blk, :, off] = buf[i, : r.n]
            del buf
            if CHECKSUM:
                back = torch.stack([forward_context.no_compile_layers[name].kv_cache[blk, :, off] for name in self._layers])
                self._log(role="loaded_checksum", key=r.key, n=r.n, checksum=checksum(back))

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor, attn_metadata, **kwargs: Any) -> None:
        if not self._producer:
            return
        md = self._get_connector_metadata()
        assert isinstance(md, NcclPdMetadata)
        for r in md.reqs:
            if r.store:
                blk, off = _slots(r.block_ids, r.n, self._bs, kv_layer.device)
                self._pending.setdefault(r.key, {})[layer_name] = kv_layer[blk, :, off]

    def wait_for_save(self):
        if not self._producer or not self._pending:
            return
        md = self._get_connector_metadata()
        n_of = {r.key: r.n for r in md.reqs if r.store}
        for key, layers in self._pending.items():
            buf = torch.stack([layers[name] for name in self._layers])
            ready = torch.cuda.Event()
            ready.record()
            self._q.put((key, buf, ready, n_of[key]))
        self._pending.clear()

    def shutdown(self):
        if self._producer and hasattr(self, "_q"):
            self._q.join()  # every queued buffer has been sent
            self._group.send_obj(None, dst=1)  # lets the receiver thread exit

    # ---------------- scheduler side ----------------
    def _key(self, request) -> str:
        k = self._keys.get(request.request_id)
        if k is None:
            k = self._keys[request.request_id] = prompt_key(request.prompt_token_ids or [])
        return k

    def get_num_new_matched_tokens(self, request, num_computed_tokens: int) -> tuple[int | None, bool]:
        if self._producer:
            return 0, False
        n = n_external(len(request.prompt_token_ids or []), self._bs)
        if n <= num_computed_tokens:
            return 0, False
        key = self._key(request)
        with _LOCK:
            hit = key in _RECEIVED
            if not hit and key in _LOADED:
                return 0, False  # resumed after preemption: its pages were freed, recompute
        if not hit:
            first = self._first_seen.setdefault(request.request_id, time.time())
            if time.time() - first < WAIT_LIMIT_S:
                return None, False  # not here yet: ask again next step
            self.missed += 1
            logger.warning("NcclPdConnector: no KV for %s after %.0fs, prefilling locally", request.request_id,
                           WAIT_LIMIT_S)
            return 0, False
        return n - num_computed_tokens, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens: int):
        if num_external_tokens > 0:
            n = n_external(len(request.prompt_token_ids or []), self._bs)
            self._need_load[request.request_id] = _Req(self._key(request), n, [], False)

    def build_connector_meta(self, scheduler_output) -> KVConnectorMetadata:
        md = NcclPdMetadata()
        for new in scheduler_output.scheduled_new_reqs:
            if new.req_id in self._need_load:
                r = self._need_load.pop(new.req_id)
                r.block_ids = list(new.block_ids[0])
                md.reqs.append(r)
            elif self._producer:
                ids = new.prompt_token_ids or []
                n = n_external(len(ids), self._bs)
                if n > 0:
                    md.reqs.append(_Req(prompt_key(ids), n, list(new.block_ids[0]), True))
        cached = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            # A preempted request that is resumed gets all its blocks again and reloads.
            if req_id in self._need_load and req_id in cached.resumed_req_ids:
                r = self._need_load.pop(req_id)
                r.block_ids = list(cached.new_block_ids[i][0])
                md.reqs.append(r)
        return md

    def request_finished(self, request, block_ids) -> tuple[bool, dict[str, Any] | None]:
        self._keys.pop(request.request_id, None)
        self._first_seen.pop(request.request_id, None)
        return False, None
