"""Colocated (PD mixed) online serving, bf16 vs static INT8 KV: `vllm serve` on one GPU and
`vllm bench serve` against it, random prompts of fixed length with ignore_eos, several
max-concurrency levels per workload. One server per arm; arms run one after the other in the
same container. Writes serve_<arm>_<in>x<out>_c<c>.json (vLLM's result) and serve_summary.json.

  python3 scripts/bench_serve.py --arms bf16,int8 --workloads 1024x256,4096x512 --conc 16,64,256
"""
import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

# int8 is the project default (RoPE-pair K scales, no smooth-K; scripts/kvq_env.sh), int8_smooth the earlier
# default (results from before the switch used it as "int8").
S = "/cache/scales/qwen2.5-7b/math_per_channel_rope_pair.safetensors"
S_SMOOTH = "/cache/scales/qwen2.5-7b/math_per_channel_max_smooth.safetensors"
INT8_ARGS = ["--kv-cache-dtype", "int8_static", "--attention-config", '{"backend":"CUSTOM"}']
ARMS = {
    "bf16": ({}, []),
    "int8": ({"KVQ_SCALES": S, "KVQ_CFG": "B_channel", "KVQ_KERNEL": "cuda"}, INT8_ARGS),
    "int8_smooth": ({"KVQ_SCALES": S_SMOOTH, "KVQ_CFG": "B_channel_smooth", "KVQ_KERNEL": "cuda"}, INT8_ARGS),
}


def wait_ready(url, proc, timeout=1200):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError("server not ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--arms", default="bf16,int8")
    ap.add_argument("--workloads", default="1024x256,4096x512")
    ap.add_argument("--conc", default="16,64,256")
    ap.add_argument("--min-prompts", type=int, default=100)
    ap.add_argument("--prompts-per-conc", type=int, default=3)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    out = Path(os.environ["OUT"])
    summary = []
    for arm in args.arms.split(","):
        env_extra, flags = ARMS[arm]
        env = {**os.environ, **env_extra}
        log = open(out / f"server_{arm}.log", "w")
        cmd = ["vllm", "serve", args.model, "--port", str(args.port), "--max-model-len", "8192",
               "--gpu-memory-utilization", "0.9", "--max-num-seqs", "256", "--no-enable-prefix-caching",
               "--seed", "0", *flags]
        print(" ".join(cmd), flush=True)
        srv = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(f"http://127.0.0.1:{args.port}/health", srv)
            for w in args.workloads.split(","):
                il, ol = (int(x) for x in w.split("x"))
                for c in (int(x) for x in args.conc.split(",")):
                    n = max(args.min_prompts, args.prompts_per_conc * c)
                    name = f"serve_{arm}_{w}_c{c}.json"
                    bench = ["vllm", "bench", "serve", "--backend", "vllm", "--model", args.model,
                             "--base-url", f"http://127.0.0.1:{args.port}", "--dataset-name", "random",
                             "--random-input-len", str(il), "--random-output-len", str(ol),
                             "--num-prompts", str(n), "--max-concurrency", str(c), "--ignore-eos",
                             "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,99",
                             "--seed", "0", "--save-result", "--result-dir", str(out), "--result-filename", name]
                    t0 = time.time()
                    rc = subprocess.call(bench)
                    row = {"arm": arm, "workload": w, "conc": c, "num_prompts": n, "rc": rc,
                           "wall_s": time.time() - t0}
                    if rc == 0 and (out / name).exists():
                        r = json.loads((out / name).read_text())
                        for k in ("request_throughput", "output_throughput", "total_token_throughput",
                                  "median_ttft_ms", "p99_ttft_ms", "mean_ttft_ms", "median_tpot_ms",
                                  "p99_tpot_ms", "mean_tpot_ms", "median_itl_ms", "p99_itl_ms",
                                  "median_e2el_ms", "completed"):
                            row[k] = r.get(k)
                    summary.append(row)
                    print(json.dumps(row), flush=True)
                    (out / "serve_summary.json").write_text(json.dumps(summary, indent=1))
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=60)
            except subprocess.TimeoutExpired:
                srv.kill()
            log.close()
            time.sleep(5)


if __name__ == "__main__":
    main()
