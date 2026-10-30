"""E4: stragglers and crashes. Per (K, straggler slowdown, crash): final accuracy, simulated wall
clock, aborted rounds and late rejections; accuracy against simulated wall clock for K = 3.

    python analysis/e4.py   ->  figures/e4_stragglers.png, figures/e4_summary.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, RUNS  # noqa: E402


def main() -> None:
    rows, curves = [], []
    for d in RUNS.glob("*_e4_*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        _, k, slow, crash = cfg["name"].split("_")
        meta = json.loads((d / "meta.json").read_text())
        m = pd.read_json(d / "metrics.jsonl", lines=True)
        # Recompute the clock with the corrected timing rule (runs before the emulator fix charged
        # a round only up to its slowest accepted client): early close only when the whole cohort
        # is in, otherwise the round lasts until the (possibly extended) deadline.
        full = (m["accepted"] == m["cohort"]) & (m["outcome"] != "abort")
        m["sim_clock_s"] = m["round_time_s"].where(full, m["deadline_s"]).cumsum()
        rows.append({"K": int(k[1:]), "slowdown": int(slow[1:]), "crash": crash, "seed": cfg["seed"],
                     "acc": float(meta["final_test_acc"]), "stalled": bool(meta.get("stalled", False)),
                     "committed": int(meta["committed"]), "aborted": int((m["outcome"] == "abort").sum()),
                     "late": int(m["late"].sum()), "sim_clock_s": float(m["sim_clock_s"].iloc[-1]),
                     "discarded_samples": int(m["discarded_samples"].sum())})
        c = m.dropna(subset=["test_acc"])[["sim_clock_s", "test_acc"]].copy()
        c["label"] = f"slow {slow[1:]}x, {'crash@10' if crash != 'none' else 'no crash'}"
        c["K"], c["seed"] = int(k[1:]), cfg["seed"]
        curves.append(c)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E4 runs")
    FIGS.mkdir(exist_ok=True)
    summary = df.groupby(["K", "slowdown", "crash"]).agg(
        acc=("acc", "mean"), committed=("committed", "mean"), aborted=("aborted", "mean"), late=("late", "mean"),
        sim_clock_s=("sim_clock_s", "mean"), stalled=("stalled", "mean"), seeds=("seed", "count")).reset_index()
    summary.to_csv(FIGS / "e4_summary.csv", index=False)

    cur = pd.concat(curves)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, k in zip(axes, [2, 3, 4], strict=True):
        for label, sub in cur[cur.K == k].groupby("label"):
            s = sub[sub.seed == sub.seed.min()]
            ax.plot(s["sim_clock_s"], s["test_acc"], label=label)
        ax.set(title=f"K = {k} of N = 5", xlabel="simulated wall clock (s)")
        ax.grid(alpha=0.3)
        ax.set_ylim(0.95, 1.0)
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(fontsize=7)
    fig.suptitle("E4: accuracy vs wall clock under stragglers (T = 15 s) and a crash at round 10")
    fig.tight_layout()
    fig.savefig(FIGS / "e4_stragglers.png", dpi=150)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
