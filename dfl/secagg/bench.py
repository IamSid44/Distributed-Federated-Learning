"""E7: what does secure aggregation cost? Times every protocol step and counts the bytes each
client sends and receives, over group size n and dropout rate, with model-sized vectors.

    python -m dfl.secagg.bench --d 1663370 --n 5 10 20 40 --drop 0 0.1 0.2 0.3 --reps 2

Runs the real protocol code in one process (no network), so it isolates computation and
message volume. Dropouts happen after key sharing and before upload, the costly case: the
server must rebuild each dropped client's key and strip its pairwise masks from every survivor.
Results go to runs/<stamp>_e7_secagg_bench/results.json (plotted by analysis/e7.py).
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from dfl.crypto import shamir
from dfl.runs import RUNS_ROOT
from dfl.secagg.protocol import SecAggClient, SecAggServer

KEY = 32
CT = 2 * (2 + shamir.SHARE_BYTES) + 12 + 16  # two encoded shares + AES-GCM nonce and tag
SHARE = 2 + shamir.SHARE_BYTES


def one(n: int, d: int, drop: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    t = max(2, math.ceil(0.667 * n))
    ids = [f"c{i:03d}" for i in range(n)]
    xs = {c: rng.integers(0, 2**32, d, dtype=np.uint64).astype(np.uint32) for c in ids}
    clients = {c: SecAggClient(c, 0, 0, t) for c in ids}
    srv = SecAggServer(0, 0, t)
    timing = {"advertise": 0.0, "share_keys": 0.0, "masked_input": 0.0, "unmask_client": 0.0}

    for c in ids:
        t0 = time.perf_counter()
        srv.add_keys(c, *clients[c].advertise())
        timing["advertise"] += time.perf_counter() - t0
    roster = srv.close_keys()
    for c in ids:
        t0 = time.perf_counter()
        cts = clients[c].share_keys(roster)
        timing["share_keys"] += time.perf_counter() - t0
        srv.add_shares(c, cts)
    mail = srv.close_shares()
    n_drop = min(int(round(drop * n)), n - t)
    dropped = set(rng.choice(ids, size=n_drop, replace=False).tolist()) if n_drop else set()
    for c in ids:
        t0 = time.perf_counter()
        y = clients[c].masked_input(mail.get(c, {}), xs[c])
        timing["masked_input"] += time.perf_counter() - t0
        if c not in dropped:
            srv.add_input(c, y)
    S, D = srv.survivor_sets()
    responses = {}
    for c in S:
        t0 = time.perf_counter()
        responses[c] = clients[c].unmask(S, D)
        timing["unmask_client"] += time.perf_counter() - t0
    t0 = time.perf_counter()
    total = srv.unmask(S, D, responses)
    server_s = time.perf_counter() - t0
    plain = np.zeros(d, dtype=np.uint32)
    for c in S:
        plain += xs[c]
    assert np.array_equal(total, plain), "masked sum != plain sum"

    per_client = {k: v / n for k, v in timing.items()}
    up = 2 * KEY + (n - 1) * CT + 4 * d + (len(S) + len(D)) * SHARE
    down = n * 2 * KEY + (n - 1) * CT
    return {"n": n, "t": t, "d": d, "drop": drop, "dropped": len(D), "seed": seed,
            "client_s": sum(per_client.values()), **{f"client_{k}_s": v for k, v in per_client.items()},
            "server_unmask_s": server_s, "client_bytes_up": up, "client_bytes_down": down,
            "plain_bytes_up": 4 * d, "overhead_up": up / (4 * d) - 1}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=1_663_370, help="vector length (mnist_cnn has 1,663,370)")
    ap.add_argument("--n", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--drop", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3])
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args(argv)
    out_dir = RUNS_ROOT / f"{time.strftime('%Y%m%d-%H%M%S')}_e7_secagg_bench"
    out_dir.mkdir(parents=True)
    rows = []
    for n in a.n:
        for drop in a.drop:
            for rep in range(a.reps):
                row = one(n, a.d, drop, seed=1000 * n + 10 * rep + int(100 * drop))
                rows.append(row)
                print(f"n={n:>3} drop={drop:.1f} rep={rep}: client {row['client_s']:.2f}s, "
                      f"server unmask {row['server_unmask_s']:.2f}s, "
                      f"up overhead {100 * row['overhead_up']:.3f}%", flush=True)
                (out_dir / "results.json").write_text(json.dumps(rows, indent=1))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
