"""E7: what does secure aggregation cost? Times every protocol step and counts the bytes each
client sends and receives, over group size n and dropout rate, for three schemes:

  classic  Bonawitz et al. 2017: every member shares and masks with every other, O(n) per client
  plus     SecAgg+ (Bell et al. 2020): only with its k = 2*ceil(log2 n) graph neighbours, O(log n)
  plain    no masking: the client uploads x_i and the server sums (the floor both are measured from)

    python -m dfl.secagg.bench --d 1663370 --n 5 10 20 40 --drop 0 0.1 0.2 0.3 --reps 2
    python -m dfl.secagg.bench --classic --plus --plain --d 100000 \\
        --n 10 20 50 100 200 500 1000 --drop 0 0.1 0.2 --reps 1      # E7 scaling sweep

Runs the real protocol code in one process (no network), so it isolates computation and
message volume. Dropouts happen after key sharing and before upload, the costly case: the
server must rebuild each dropped client's key and strip its pairwise masks from every
surviving neighbour. Bytes are payload bytes (keys, ciphertexts, shares, client ids, the masked
vector), without gRPC framing. A SecAgg+ run whose dropouts leave some neighbourhood below t
fails (as the deployed leader would) and is recorded with ok = False. Classic runs stop at
--classic-max-n (its cost grows as n^2 overall). Results go to
runs/<stamp>_e7_secagg_bench/results.json (plotted by analysis/e7.py).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from dfl.runs import RUNS_ROOT
from dfl.secagg.graph import neighbourhoods, plus_degree, plus_threshold, unmask_feasible
from dfl.secagg.protocol import SecAggAbort, SecAggClient, SecAggServer

PHASES = ("advertise", "share_keys", "masked_input", "unmask_client")


def _ids_bytes(ids) -> int:
    return sum(len(c.encode()) for c in ids)


def _x(seed: int, i: int, d: int) -> np.ndarray:
    return np.random.default_rng((seed, i)).integers(0, 2**32, d, dtype=np.uint64).astype(np.uint32)


def one(n: int, d: int, drop: float, seed: int, scheme: str = "classic", degree: int = 0,
        t_frac: float = 0.5, threshold_frac: float = 0.667) -> dict:
    rng = np.random.default_rng(seed)
    ids = [f"c{i:04d}" for i in range(n)]
    if scheme == "plus":
        k = plus_degree(n, degree)
        t = plus_threshold(k, t_frac)
        graph = neighbourhoods(seed, 0, 0, ids, k)
    else:
        k, t, graph = n - 1, max(2, math.ceil(threshold_frac * n)), None
    n_drop = int(round(drop * n)) if scheme == "plus" else min(int(round(drop * n)), n - t)
    dropped = set(rng.choice(ids, size=n_drop, replace=False).tolist()) if n_drop else set()
    S = [c for c in ids if c not in dropped]
    if scheme == "plain":
        k = t = 0
    row = {"scheme": scheme, "n": n, "k": k, "t": t, "d": d, "drop": drop, "dropped": len(dropped),
           "seed": seed, "ok": True, "error": ""}
    plain = np.zeros(d, dtype=np.uint32)
    up = np.zeros(n, dtype=np.int64)
    down = np.zeros(n, dtype=np.int64)
    timing = dict.fromkeys(PHASES, 0.0)
    pos = {c: i for i, c in enumerate(ids)}

    if scheme == "plain":
        total = np.zeros(d, dtype=np.uint32)
        server_sum = 0.0
        for c in S:
            x = _x(seed, pos[c], d)
            plain += x
            t0 = time.perf_counter()
            y = x.copy()  # the client's whole job: send x
            timing["masked_input"] += time.perf_counter() - t0
            up[pos[c]] += y.nbytes
            t0 = time.perf_counter()
            total += y
            server_sum += time.perf_counter() - t0
        assert np.array_equal(total, plain)
        return {**row, **_summary(row, timing, up, down, S, server_sum, 0.0)}

    clients = {c: SecAggClient(c, 0, 0, t, neighbours=None if graph is None else graph[c]) for c in ids}
    srv = SecAggServer(0, 0, t, neighbours=graph)
    for c in ids:
        t0 = time.perf_counter()
        keys = clients[c].advertise()
        timing["advertise"] += time.perf_counter() - t0
        srv.add_keys(c, *keys)
        up[pos[c]] += sum(map(len, keys))
    srv.close_keys()
    for c in ids:
        roster = srv.roster_for(c)
        down[pos[c]] += sum(len(a) + len(b) for a, b in roster.values()) + _ids_bytes(roster)
        t0 = time.perf_counter()
        cts = clients[c].share_keys(roster)
        timing["share_keys"] += time.perf_counter() - t0
        srv.add_shares(c, cts)
        up[pos[c]] += sum(map(len, cts.values())) + _ids_bytes(cts)
    mail = srv.close_shares()
    total = np.zeros(d, dtype=np.uint32)
    server_sum = 0.0
    for c in ids:
        box = mail.get(c, {})
        down[pos[c]] += sum(map(len, box.values())) + _ids_bytes(box)
        x = _x(seed, pos[c], d)
        t0 = time.perf_counter()
        y = clients[c].masked_input(box, x)
        timing["masked_input"] += time.perf_counter() - t0
        if c in dropped:
            continue
        plain += x
        up[pos[c]] += y.nbytes
        t0 = time.perf_counter()
        total += y
        server_sum += time.perf_counter() - t0
    D = sorted(dropped)
    why = unmask_feasible(graph, S, D, t) if graph is not None else None
    if why:
        return {**row, "ok": False, "error": why, **_summary(row, timing, up, down, S, server_sum, 0.0)}
    responses = {}
    for c in S:
        hood = None if graph is None else {c, *graph[c]}
        s_c = S if hood is None else [x for x in S if x in hood]
        d_c = D if hood is None else [x for x in D if x in hood]
        down[pos[c]] += _ids_bytes(s_c) + _ids_bytes(d_c)  # the UnmaskRequest it gets
        t0 = time.perf_counter()
        responses[c] = clients[c].unmask(s_c, d_c)
        timing["unmask_client"] += time.perf_counter() - t0
        up[pos[c]] += sum(len(o.encode()) + len(sh) for part in responses[c] for o, sh in part.items())
    t0 = time.perf_counter()
    try:
        result = srv.unmask(S, D, responses, total=total)
    except SecAggAbort as e:
        return {**row, "ok": False, "error": str(e), **_summary(row, timing, up, down, S, server_sum, 0.0)}
    server_unmask = time.perf_counter() - t0
    assert np.array_equal(result, plain), "masked sum != plain sum"
    return {**row, **_summary(row, timing, up, down, S, server_sum, server_unmask)}


def _summary(row: dict, timing: dict, up: np.ndarray, down: np.ndarray, S: list[str],
             server_sum: float, server_unmask: float) -> dict:
    n, d = row["n"], row["d"]
    per_client = {k: v / n for k, v in timing.items()}
    vec = 4 * d
    surv = np.array([int(c[1:]) for c in S], dtype=np.int64)  # ids are c<index>
    up_s = up[surv]
    proto = up_s - vec + down[surv]  # everything but the vector itself, for a survivor
    return {"client_s": sum(per_client.values()), **{f"client_{k}_s": v for k, v in per_client.items()},
            "server_sum_s": server_sum, "server_unmask_s": server_unmask,
            "server_s": server_sum + server_unmask,
            "client_bytes_up": float(up_s.mean()), "client_bytes_down": float(down[surv].mean()),
            "client_proto_bytes": float(np.mean(proto)), "client_proto_bytes_max": int(np.max(proto)),
            "plain_bytes_up": vec, "overhead_up": float(up_s.mean()) / vec - 1}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=1_663_370, help="vector length (mnist_cnn has 1,663,370)")
    ap.add_argument("--n", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--drop", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--plus", action="store_true", help="run SecAgg+ (instead of classic unless --classic)")
    ap.add_argument("--classic", action="store_true", help="run classic SecAgg (the default without --plus)")
    ap.add_argument("--plain", action="store_true", help="also run the no-masking baseline")
    ap.add_argument("--degree", type=int, default=0, help="SecAgg+ graph degree k (0: 2*ceil(log2 n))")
    ap.add_argument("--t-frac", type=float, default=0.5, help="SecAgg+ threshold t = ceil(t_frac*k) + 1")
    ap.add_argument("--classic-max-n", type=int, default=200)
    a = ap.parse_args(argv)
    schemes = (["classic"] if a.classic or not a.plus else []) + (["plus"] if a.plus else []) \
        + (["plain"] if a.plain else [])
    # n and pid in the name: array tasks (one n each) often start in the same second on a shared filesystem
    out_dir = RUNS_ROOT / f"{time.strftime('%Y%m%d-%H%M%S')}-n{a.n[0]}-{os.getpid()}_e7_secagg_bench"
    out_dir.mkdir(parents=True)
    rows = []
    for n in a.n:
        for scheme in schemes:
            if scheme == "classic" and n > a.classic_max_n:
                continue
            for drop in a.drop:
                for rep in range(a.reps):
                    row = one(n, a.d, drop, seed=1000 * n + 10 * rep + int(100 * drop), scheme=scheme,
                              degree=a.degree, t_frac=a.t_frac)
                    rows.append(row)
                    status = "ok" if row["ok"] else f"FAILED ({row['error']})"
                    print(f"{scheme:>7} n={n:>4} k={row['k']:>3} t={row['t']:>3} drop={drop:.2f} rep={rep}: "
                          f"client {1e3 * row['client_s']:8.1f} ms, {row['client_proto_bytes'] / 1e3:8.1f} kB "
                          f"protocol, server {row['server_s']:7.2f} s, {status}", flush=True)
                    (out_dir / "results.json").write_text(json.dumps(rows, indent=1))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
