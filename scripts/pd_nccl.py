"""PD disaggregation with a real GPU-to-GPU KV transfer (kvq/pd_nccl.py), bf16 vs static INT8 KV.

Two processes on two GPUs of one container, started together:
  --role producer : prefill instance (max_tokens=1) on GPU 0 (CUDA_VISIBLE_DEVICES=0,1); after each
                    request's prefill its KV pages go to the consumer with ncclSend;
  --role consumer : decode instance on GPU 1 (CUDA_VISIBLE_DEVICES=1,0); a request waits in the
                    scheduler until its KV has arrived, loads it into its pages and decodes.
Both submit all requests at the same moment (file barrier after both engines are up), so the
consumer's TTFT (engine queue -> first token) covers the producer's prefill, the transfer, the
load and the first decode step; "local TTFT" (first scheduled -> first token) is the consumer's
own part. Every transfer is logged by the connector (bytes, CUDA-event time).
  --role colocated: one engine on one GPU does both (PD mixed), same requests and metrics.
  --role bw       : NCCL send/recv bandwidth between the two GPUs (run as rank 0 and rank 1).

Workloads: --workload gsm8k (n questions, greedy, accuracy) or long:<ctx> (n random-token prompts
of ctx tokens, --max-tokens tokens each with ignore_eos).
"""
import argparse
import json
import os
import random
import statistics
import time
from pathlib import Path


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def barrier(d: Path, me: str, other: str, timeout=1800):
    (d / f"{me}.ready").touch()
    t0 = time.time()
    while not (d / f"{other}.ready").exists():
        if time.time() - t0 > timeout:
            raise TimeoutError(f"{other} never got ready")
        time.sleep(0.2)


def bandwidth(args):
    import torch
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.utils import StatelessProcessGroup

    torch.cuda.set_device(0)
    g = StatelessProcessGroup.create("127.0.0.1", args.port, args.rank, 2)
    comm = PyNcclCommunicator(g, device=torch.device("cuda:0"))
    rows = []
    for mb in [1, 4, 16, 64, 256, 1024]:
        buf = torch.ones(mb * 2 ** 20, dtype=torch.uint8, device="cuda")
        times = []
        for it in range(12):
            g.barrier()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            if args.rank == 0:
                comm.send(buf, dst=1)
            else:
                comm.recv(buf, src=0)
            e.record()
            e.synchronize()
            if it >= 2:
                times.append(s.elapsed_time(e))
        ms = statistics.median(times)
        rows.append({"mb": mb, "ms": ms, "GBps": mb * 2 ** 20 / ms / 1e6})
        print(json.dumps({"rank": args.rank, **rows[-1]}), flush=True)
    if args.rank == 1:
        with open(f"{os.environ['OUT']}/pd_nccl_bw.json", "w") as f:
            json.dump(rows, f, indent=1)


def check(args):
    """After a producer / consumer / colocated round with KVQ_PD_CHECKSUM=1: every request's pages as gathered on P
    against the same pages read back from D's cache after loading, and the consumer's answers against the colocated
    run's (flips, identical outputs)."""
    out = Path(os.environ["OUT"])
    base = f"pd_nccl_{args.label}_{args.workload.replace(':', '')}"

    def rows(role, kind):
        p = out / f"{base}_{role}_{kind}.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    sent = {r["key"]: r["checksum"] for r in rows("producer", "transfers") if r["role"] == "sent_checksum"}
    loaded = {r["key"]: r["checksum"] for r in rows("consumer", "transfers") if r["role"] == "loaded_checksum"}
    both = sent.keys() & loaded.keys()
    res = {"label": args.label, "sent": len(sent), "loaded": len(loaded), "matched_keys": len(both),
           "checksum_equal": sum(sent[k] == loaded[k] for k in both)}
    pd, co = rows("consumer", "outputs"), rows("colocated", "outputs")
    if pd and co:
        res.update(consumer_acc=sum(r["correct"] for r in pd) / len(pd), colocated_acc=sum(r["correct"] for r in co) / len(co),
                   gained=sum(a["correct"] and not b["correct"] for a, b in zip(pd, co)),
                   lost=sum(b["correct"] and not a["correct"] for a, b in zip(pd, co)),
                   identical_outputs=sum(a["text"] == b["text"] for a, b in zip(pd, co)) / len(pd))
    print("[pd_check] " + json.dumps(res), flush=True)
    with open(out / f"{base}_check.json", "w") as f:
        json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--role", required=True, choices=["producer", "consumer", "colocated", "bw", "check"])
    ap.add_argument("--label", default="")
    ap.add_argument("--workload", default="gsm8k")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--port", type=int, default=29611)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--sync", default="/tmp/pd_sync")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--llm", default="{}")
    args = ap.parse_args()
    for kv in args.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    if args.role == "bw":
        return bandwidth(args)
    if args.role == "check":
        return check(args)

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from kvq import data, evaluate

    out = Path(os.environ["OUT"])
    tag = f"{args.label}_{args.workload.replace(':', '')}_{args.role}"
    stats = out / f"pd_nccl_{tag}_transfers.jsonl"
    kwargs = dict(max_model_len=8192, gpu_memory_utilization=0.85, seed=0, enable_prefix_caching=False,
                  disable_log_stats=False)
    if args.role != "colocated":
        role = "kv_producer" if args.role == "producer" else "kv_consumer"
        kwargs["kv_transfer_config"] = {
            "kv_connector": "NcclPdConnector", "kv_connector_module_path": "kvq.pd_nccl", "kv_role": role,
            "kv_connector_extra_config": {"port": args.port, "stats": str(stats)}}
    if args.role == "producer":
        # Whole prompts in one step: the pages are gathered from the step that computed them.
        kwargs.update(enable_chunked_prefill=False, max_num_batched_tokens=16384)
    if args.role == "consumer":
        kwargs["gpu_memory_utilization"] = 0.8  # room for KV buffers that arrived but are not loaded yet
    kwargs.update(json.loads(args.llm))
    llm = LLM(args.model, **kwargs)

    if args.workload == "gsm8k":
        rows = data.gsm8k(args.n)
        tok = llm.get_tokenizer()
        # Same ids on both instances (the connector matches requests by prompt hash).
        # chat_kwargs: KVQ_THINKING for Qwen3 ({} when unset, the Qwen2.5 runs)
        texts = [tok.apply_chat_template(data.math_messages(r["question"]), add_generation_prompt=True,
                                         tokenize=False, **data.chat_kwargs()) for r in rows]
        prompts = [TokensPrompt(prompt_token_ids=tok.encode(t, add_special_tokens=False)) for t in texts]
        sp = SamplingParams(temperature=0, max_tokens=args.max_tokens)
    else:
        ctx = int(args.workload.split(":")[1])
        rng = random.Random(0)
        rows = None
        prompts = [TokensPrompt(prompt_token_ids=[rng.randrange(1000, 100000) for _ in range(ctx)])
                   for _ in range(args.n)]
        sp = SamplingParams(temperature=0, max_tokens=args.max_tokens, ignore_eos=True)
    if args.role == "producer":
        sp = SamplingParams(temperature=0, max_tokens=1)

    if args.role != "colocated":
        sync = Path(args.sync)
        sync.mkdir(exist_ok=True)
        barrier(sync, args.role, "consumer" if args.role == "producer" else "producer")
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    wall = time.perf_counter() - t0
    ptoks = sum(len(p["prompt_token_ids"]) for p in prompts)
    res = {"label": args.label, "role": args.role, "workload": args.workload, "n": len(prompts),
           "prompt_tokens": ptoks, "wall_s": wall}
    if args.role == "producer":
        # The sender thread may still be draining: wait until every request's send is logged.
        t1 = time.time()
        sends = []
        while time.time() - t1 < 600:
            sends = [json.loads(line) for line in stats.read_text().splitlines()] if stats.exists() else []
            if len(sends) >= len(prompts):
                break
            time.sleep(0.5)
        nb = sum(s["bytes"] for s in sends)
        nt = sum(s["n"] for s in sends)
        ms = [s["ms"] for s in sends]
        res.update(sends=len(sends), sent_bytes=nb, sent_tokens=nt, bytes_per_token=nb / max(nt, 1),
                   send_ms_p50=pct(ms, 50), send_ms_p99=pct(ms, 99), send_ms_sum=sum(ms),
                   send_GBps_agg=nb / max(sum(ms), 1e-9) / 1e6,
                   send_ms_per_req_mean=sum(ms) / max(len(ms), 1))
    else:
        ttft, local, tpot = [], [], []
        for o in outs:
            m = o.metrics
            if m is None:
                continue
            ttft.append(m.first_token_ts - m.queued_ts)
            local.append(m.first_token_ts - m.scheduled_ts)
            if m.num_generation_tokens > 1:
                tpot.append((m.last_token_ts - m.first_token_ts) / (m.num_generation_tokens - 1))
        gen = sum(len(o.outputs[0].token_ids) for o in outs)
        res.update(ttft_ms_p50=1e3 * pct(ttft, 50), ttft_ms_p99=1e3 * pct(ttft, 99),
                   ttft_ms_mean=1e3 * statistics.mean(ttft),
                   local_ttft_ms_p50=1e3 * pct(local, 50), local_ttft_ms_p99=1e3 * pct(local, 99),
                   tpot_ms_p50=1e3 * pct(tpot, 50), tpot_ms_p99=1e3 * pct(tpot, 99),
                   tpot_ms_mean=1e3 * statistics.mean(tpot), output_tokens=gen, output_tok_per_s=gen / wall)
        if rows is not None:
            res["accuracy"] = sum(evaluate.math_correct(o.outputs[0].text, r["answer"])
                                  for o, r in zip(outs, rows)) / len(rows)
            with open(out / f"pd_nccl_{tag}_outputs.jsonl", "w") as f:  # for flips between roles (--role check)
                f.writelines(json.dumps({"i": i, "text": o.outputs[0].text,
                                         "correct": evaluate.math_correct(o.outputs[0].text, r["answer"])}) + "\n"
                             for i, (o, r) in enumerate(zip(outs, rows)))
        if args.role == "consumer" and stats.exists():
            recv = [r for r in map(json.loads, stats.read_text().splitlines()) if r["role"] == "recv"]
            ms = [r["ms"] for r in recv]
            nb = sum(r["bytes"] for r in recv)
            res.update(received=len(recv), recv_bytes=nb, recv_tokens=sum(r["n"] for r in recv),
                       recv_ms_p50=pct(ms, 50) if recv else None, recv_ms_p99=pct(ms, 99) if recv else None,
                       recv_ms_sum=sum(ms), recv_GBps_agg=nb / max(sum(ms), 1e-9) / 1e6,
                       recv_MB_per_req=nb / max(len(recv), 1) / 2 ** 20)
    print(json.dumps(res), flush=True)
    with open(out / f"pd_nccl_{tag}.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
