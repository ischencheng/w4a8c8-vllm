"""Offline EP load simulation from captured routing (scripts/capture_routing.py): how unbalanced are the EP ranks
under vLLM's default static placement, and how much of that an EPLB placement removes.

    python3 scripts/ep_load_sim.py --routing a.npz [b.npz ...] [--train other.npz] [--ranks 2 4 8] \
        [--decode-b 1 4 16 64 256] [--steps 3000] [--json out.json]
    python3 scripts/ep_load_sim.py --selftest

Steps are rebuilt from the per-token rows: rows [0, prompt_len) of a request are its prefill, the rest one decode
forward each. Decode at concurrency B keeps B requests in flight (a finished one is replaced by the next; decode-only
steps). Prefill packs the uncached prompt rows of consecutive requests into chunks of 2048 (vLLM's default
max_num_batched_tokens); "uncached" drops the rows a request shares with the first request's routing (the 5-shot
prefix of gsm8k hits the prefix cache), and "nocache" keeps all of them.

Per step s, layer l and rank r: T = token-expert pairs on r (compute-bound prefill), D = distinct experts r has to read
(weight-bandwidth-bound decode), tau = a * D + b * T with a = 1.18 us per expert read and b = 28.7 ns per pair, both
inferred in the plan from moe-w4a8.md section 5, not calibrated. rho_X = sum_{s,l} max_r X / sum_{s,l} mean_r X
(every layer ends with a collective, so all ranks wait for the slowest one at every layer); rho_X_steplevel sums the
layers before taking the max (the plan's "slowest rank vs mean", a lower bound of rho_X).
Placements: linear (rank r owns experts [r N/R, (r+1) N/R), vLLM's default), random (mean of 8 per-layer random
permutations), eplb (vLLM's DefaultEplbPolicy for one node: replicate_experts then balanced_packing on the token
counts of the training steps; 0, R and 2R redundant experts, a replicated expert's tokens split evenly, its expected
distinct reads 1 - (1 - 1/m)^c per replica) and oracle (balanced_packing on each step's own counts, a floor no static
placement reaches). By default the placement trains on the first --train-frac of the steps of the same workload and
is scored on the rest; --train scores a placement trained on another workload.
"""
import argparse
import json

import numpy as np

A_US, B_US = 1.18, 0.0287  # per expert read, per token-expert pair (inferred, plan section 2.3)
CHUNK = 2048


# balanced_packing and replicate_experts follow vLLM 0.33's DefaultEplbPolicy (vllm/distributed/eplb/policy/
# default.py, Apache-2.0, adapted from DeepSeek EPLB), unchanged except for the names.
def balanced_packing(weight, num_packs):
    num_layers, num_groups = weight.shape
    per = num_groups // num_packs
    indices = np.argsort(-weight, axis=-1, kind="stable")
    pack_index = np.full((num_layers, num_groups), -1, dtype=np.int64)
    for li in range(num_layers):
        w = np.zeros(num_packs)
        items = np.zeros(num_packs, dtype=np.int64)
        for g in indices[li]:
            p = int(np.argmin(w))
            pack_index[li, g] = p
            w[p] += weight[li, g]
            items[p] += 1
            if items[p] == per:
                w[p] = np.inf
    return pack_index


def replicate_experts(weight, num_phy):
    n, num_log = weight.shape
    phy2log = np.tile(np.arange(num_phy, dtype=np.int64), (n, 1))
    logcnt = np.ones((n, num_log), dtype=np.int64)
    ar = np.arange(n)
    for i in range(num_log, num_phy):
        red = np.argmax(weight / logcnt, axis=-1)
        phy2log[:, i] = red
        logcnt[ar, red] += 1
    return phy2log, logcnt


def placement_matrix(phy2log, rank_of_phy, n_exp, n_ranks):
    """K[l, e, r] = replicas of logical expert e on rank r."""
    L = phy2log.shape[0]
    K = np.zeros((L, n_exp, n_ranks))
    for li in range(L):
        np.add.at(K[li], (phy2log[li], rank_of_phy[li]), 1)
    return K


def linear(L, N, R):
    return placement_matrix(np.tile(np.arange(N), (L, 1)), np.tile(np.arange(N) // (N // R), (L, 1)), N, R)


def random_perm(L, N, R, rng):
    p = np.stack([rng.permutation(N) for _ in range(L)])
    return placement_matrix(np.tile(np.arange(N), (L, 1)), p // (N // R), N, R)


def eplb(train_counts, R, redundant):
    L, N = train_counts.shape
    phy2log, logcnt = replicate_experts(train_counts.astype(np.float64), N + redundant)
    per_phy = np.take_along_axis(train_counts / logcnt, phy2log, axis=1)
    return placement_matrix(phy2log, balanced_packing(per_phy, R), N, R)


def loads(C, K):
    """C [S, L, N] counts per step, K [L, N, R] -> T, D [S, L, R]."""
    m = K.sum(-1)                                   # replicas per expert [L, N]
    share = K / m[..., None]                        # token share of each rank
    T = np.einsum("sln,lnr->slr", C, share)
    touch = 1.0 - (1.0 - 1.0 / m[None]) ** C        # per replica; m = 1 gives 1[c > 0]
    D = np.einsum("sln,lnr->slr", touch, K)
    return T, D


def rho(X):
    return float(X.max(-1).sum() / X.mean(-1).sum())


def rho_step(X):
    Y = X.sum(1)
    return float(Y.max(-1).sum() / Y.mean(-1).sum())


def metrics(C, K):
    T, D = loads(C, K)
    tau = A_US * D + B_US * T
    return {"rho_tok": rho(T), "rho_dist": rho(D), "rho_time": rho(tau), "rho_time_steplevel": rho_step(tau),
            "saturation": float(D.mean() / (K.sum((1, 2)).mean() / K.shape[-1]))}


def oracle(C, R):
    """Per-step balanced_packing on token counts (no replicas): the floor of static placements."""
    S, L, N = C.shape
    out = {"rho_tok": 0.0, "rho_dist": 0.0, "rho_time": 0.0}
    acc = {k: [0.0, 0.0] for k in out}
    for s in range(S):
        K = placement_matrix(np.tile(np.arange(N), (L, 1)), balanced_packing(C[s], R), N, R)
        T, D = loads(C[s:s + 1], K)
        for k, X in (("rho_tok", T), ("rho_dist", D), ("rho_time", A_US * D + B_US * T)):
            acc[k][0] += X.max(-1).sum()
            acc[k][1] += X.mean(-1).sum()
    return {k: float(v[0] / v[1]) for k, v in acc.items()}


def load_npz(path):
    z = np.load(path)
    ex, plen, rows = z["experts"], z["prompt_len"], z["rows"]
    starts = np.concatenate([[0], np.cumsum(rows)[:-1]])
    return ex, plen, rows, starts


def counts_of(ex, row_sets, N):
    """row_sets: list of index arrays -> C [S, L, N]."""
    L = ex.shape[1]
    C = np.zeros((len(row_sets), L, N), dtype=np.float32)
    lay = np.arange(L)[None, :, None]
    for s, idx in enumerate(row_sets):
        e = ex[idx].astype(np.int64)                 # [n, L, k]
        flat = (lay * N + e).reshape(-1)
        C[s] = np.bincount(flat, minlength=L * N).reshape(L, N)
    return C


def decode_steps(plen, rows, starts, B, max_steps, rng):
    order = rng.permutation(len(rows))
    queue = [(starts[i] + plen[i], starts[i] + rows[i]) for i in order if rows[i] > plen[i]]
    active, nxt, steps = [], 0, []
    while len(steps) < max_steps:
        while len(active) < B and nxt < len(queue):
            active.append(list(queue[nxt]))
            nxt += 1
        if not active:
            break
        steps.append(np.array([a[0] for a in active]))
        for a in active:
            a[0] += 1
        active = [a for a in active if a[0] < a[1]]
    return steps


def shared_prefix(ex, plen, starts):
    """Rows each request shares with request 0's routing (prefix-cache hits under identical prompts' heads)."""
    ref = ex[starts[0]:starts[0] + plen[0]]
    out = []
    for p, s in zip(plen, starts):
        n = min(p, len(ref))
        same = np.all(ex[s:s + n] == ref[:n], axis=(1, 2))
        out.append(int(np.argmin(same)) if not same.all() else n)
    out[0] = 0
    return np.array(out)


def prefill_steps(plen, starts, skip, max_steps):
    rows = np.concatenate([np.arange(s + k, s + p) for s, p, k in zip(starts, plen, skip)])
    return [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)][:max_steps]


def evaluate(C_train, C_eval, R, rng):
    L, N = C_eval.shape[1:]
    res = {"linear": metrics(C_eval, linear(L, N, R))}
    rnd = [metrics(C_eval, random_perm(L, N, R, rng)) for _ in range(8)]
    res["random"] = {k: float(np.mean([r[k] for r in rnd])) for k in rnd[0]}
    res["random_std_rho_time"] = float(np.std([r["rho_time"] for r in rnd]))
    tc = C_train.sum(0)
    for red in (0, R, 2 * R):
        res[f"eplb_r{red}"] = metrics(C_eval, eplb(tc, R, red))
    res["oracle"] = oracle(C_eval[: min(len(C_eval), 400)], R)
    return res


def selftest():
    rng = np.random.default_rng(0)
    N, K, L = 128, 8, 4
    for B, R, want in ((64, 2, (1.04, 1.01)), (64, 4, (1.09, 1.02))):
        C = np.zeros((800, L, N), dtype=np.float32)
        for s in range(800):
            for li in range(L):
                for _ in range(B):
                    C[s, li, rng.choice(N, K, replace=False)] += 1
        m = metrics(C, linear(L, N, R))
        print(f"uniform B={B} R={R}: rho_tok {m['rho_tok']:.3f} rho_dist {m['rho_dist']:.3f} (reference {want})")
        assert abs(m["rho_tok"] - want[0]) < 0.02 and abs(m["rho_dist"] - want[1]) < 0.02
    # skewed: hot experts contiguous (worst case for linear); EPLB should come back near the oracle
    w = 1 / (np.arange(N) + 1.0)
    w /= w.sum()
    C = np.zeros((600, L, N), dtype=np.float32)
    for s in range(600):
        for li in range(L):
            for _ in range(256):
                C[s, li, rng.choice(N, K, replace=False, p=w)] += 1
    lin, ep = metrics(C[300:], linear(L, N, 4)), metrics(C[300:], eplb(C[:300].sum(0), 4, 0))
    print(f"zipf(1) B=256 R=4: linear rho_tok {lin['rho_tok']:.3f}, eplb {ep['rho_tok']:.3f}")
    assert lin["rho_tok"] > 1.3 and ep["rho_tok"] < 1.1
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routing", nargs="*", default=[])
    ap.add_argument("--train", help="npz whose steps train the placement (default: the first part of each workload)")
    ap.add_argument("--ranks", nargs="+", type=int, default=[2, 4, 8])
    ap.add_argument("--decode-b", nargs="+", type=int, default=[1, 4, 16, 64, 256])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--train-frac", type=float, default=0.25)
    ap.add_argument("--experts", type=int, default=128)
    ap.add_argument("--json")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    rng = np.random.default_rng(0)
    N, out = a.experts, {}
    train_src = load_npz(a.train) if a.train else None
    for path in a.routing:
        ex, plen, rows, starts = load_npz(path)
        assert ex.max() < N
        skip = shared_prefix(ex, plen, starts)
        regimes = {f"decode_b{B}": decode_steps(plen, rows, starts, B, a.steps, rng) for B in a.decode_b}
        regimes["prefill_nocache"] = prefill_steps(plen, starts, np.zeros_like(skip), a.steps)
        regimes["prefill_uncached"] = prefill_steps(plen, starts, skip, a.steps)
        out[path] = {"requests": len(rows), "rows": int(rows.sum()), "mean_shared_prefix": float(skip[1:].mean()),
                     "regimes": {}}
        for name, steps in regimes.items():
            C = counts_of(ex, steps, N)
            if train_src is not None:
                tex, tpl, trows, tst = train_src
                tsteps = (decode_steps(tpl, trows, tst, int(name[8:]), a.steps, rng) if name.startswith("decode")
                          else prefill_steps(tpl, tst, np.zeros(len(tpl), dtype=np.int64), a.steps))
                C_train, C_eval = counts_of(tex, tsteps, N), C
            else:
                cut = max(1, int(len(C) * a.train_frac))
                C_train, C_eval = C[:cut], C[cut:]
            r = {"steps": len(C_eval), "rows_per_step": float(np.mean([len(s) for s in steps]))}
            for R in a.ranks:
                r[f"ep{R}"] = evaluate(C_train, C_eval, R, rng)
            out[path]["regimes"][name] = r
            line = " ".join(f"EP{R}: lin {r[f'ep{R}']['linear']['rho_time']:.3f} "
                            f"eplb {r[f'ep{R}']['eplb_r0']['rho_time']:.3f} "
                            f"orc {r[f'ep{R}']['oracle']['rho_time']:.3f}" for R in a.ranks)
            print(f"[sim] {path.split('/')[-1]} {name} steps={len(C_eval)} rows/step={r['rows_per_step']:.0f} "
                  f"rho_time {line}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
