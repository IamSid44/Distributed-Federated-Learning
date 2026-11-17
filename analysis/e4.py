"""E4: stragglers and crashes. Per (K, straggler slowdown, crash): final accuracy, simulated wall
clock, aborted rounds and late rejections; accuracy against simulated wall clock, one panel per K.

    python analysis/e4.py [--tag cifar]  ->  figures/e4_stragglers.png, figures/e4_summary.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import grid_runs, out_name, parse_args, prefix  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    tag = parse_args(__doc__, argv).tag
    rows, curves, cfg0 = [], [], None
    for r in grid_runs(prefix("e4", tag)):
        k, slow, crash = r.parts
        cfg0 = cfg0 or r.cfg
        meta, m = r.meta, r.metrics()
        # Recompute the clock with the corrected timing rule (runs before the emulator fix charged
        # a round only up to its slowest accepted client): early close only when the whole cohort
        # is in, otherwise the round lasts until the (possibly extended) deadline.
        full = (m["accepted"] == m["cohort"]) & (m["outcome"] != "abort")
        m["sim_clock_s"] = m["round_time_s"].where(full, m["deadline_s"]).cumsum()
        rows.append({"K": int(k[1:]), "slowdown": int(slow[1:]), "crash": crash, "seed": r.seed,
                     "acc": float(meta["final_test_acc"]), "stalled": bool(meta.get("stalled", False)),
                     "committed": int(meta["committed"]), "aborted": int((m["outcome"] == "abort").sum()),
                     "late": int(m["late"].sum()), "sim_clock_s": float(m["sim_clock_s"].iloc[-1]),
                     "discarded_samples": int(m["discarded_samples"].sum())})
        crash_rounds = sorted((r.cfg["sim"].get("crash") or {}).values())
        c = m.dropna(subset=["test_acc"])[["sim_clock_s", "test_acc"]].copy()
        c["label"] = f"slow {slow[1:]}x, {'crash@' + str(crash_rounds[0]) if crash_rounds else 'no crash'}"
        c["K"], c["seed"] = int(k[1:]), r.seed
        curves.append(c)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E4 runs")
    out_name("e4", "summary", tag).parent.mkdir(exist_ok=True)
    summary = df.groupby(["K", "slowdown", "crash"]).agg(
        acc=("acc", "mean"), committed=("committed", "mean"), aborted=("aborted", "mean"), late=("late", "mean"),
        sim_clock_s=("sim_clock_s", "mean"), stalled=("stalled", "mean"), seeds=("seed", "count")).reset_index()
    summary.to_csv(out_name("e4", "summary", tag, "csv"), index=False)

    cur = pd.concat(curves)
    ks = sorted(cur.K.unique())
    n, cohort = cfg0["clients"]["n"], cfg0["round"].get("cohort_size") or cfg0["clients"]["n"]
    fig, axes = plt.subplots(1, len(ks), figsize=(5 * len(ks), 4), sharey=True, squeeze=False)
    for ax, k in zip(axes[0], ks, strict=True):
        for label, sub in cur[cur.K == k].groupby("label"):
            s = sub[sub.seed == sub.seed.min()]
            ax.plot(s["sim_clock_s"], s["test_acc"], label=label)
        ax.set(title=f"K = {k} of cohort {cohort} (N = {n})", xlabel="simulated wall clock (s)")
        ax.grid(alpha=0.3)
        if not tag:
            ax.set_ylim(0.95, 1.0)
    axes[0][0].set_ylabel("test accuracy")
    axes[0][0].legend(fontsize=7)
    deadline = cfg0["round"]["deadline"]["fixed_s"]
    fig.suptitle(f"E4{f' ({tag})' if tag else ''}: accuracy vs wall clock under stragglers (T = {deadline:g} s) "
                 "and crashes")
    fig.tight_layout()
    fig.savefig(out_name("e4", "stragglers", tag), dpi=150)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
