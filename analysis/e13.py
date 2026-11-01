"""E13 (WS7): uplink compression, bytes vs accuracy.

    python analysis/e13.py   ->  figures/e13_compression.png, figures/e13_summary.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, RUNS  # noqa: E402

LABELS = {"none": "float32", "q8": "8-bit", "qsgd16": "QSGD s=16", "qsgd4": "QSGD s=4", "topk10": "top-10% + EF",
          "topk1": "top-1% + EF", "topk01": "top-0.1% + EF", "topk1noef": "top-1%, no EF"}


def main() -> None:
    rows, curves = [], []
    for d in RUNS.glob("*_e13_*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if not cfg["name"].startswith("e13_"):
            continue
        method = cfg["name"].removeprefix("e13_")
        meta = json.loads((d / "meta.json").read_text())
        m = pd.read_json(d / "metrics.jsonl", lines=True)
        m = m[m["outcome"] == "commit"]
        m["up_MB"] = m["bytes_up"].cumsum() / 1e6
        rows.append({"method": method, "seed": cfg["seed"], "final_acc": meta["final_test_acc"],
                     "uplink_MB_per_round": float(m["bytes_up"].mean()) / 1e6,
                     "uplink_MB_total": float(m["up_MB"].iloc[-1])})
        ev = m.dropna(subset=["test_acc"])
        curves.append(ev[["up_MB", "test_acc"]].assign(method=method, seed=cfg["seed"]))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E13 runs")
    FIGS.mkdir(exist_ok=True)
    summary = df.groupby("method").agg(final_acc=("final_acc", "mean"), acc_std=("final_acc", "std"),
                                       uplink_MB_per_round=("uplink_MB_per_round", "mean"),
                                       uplink_MB_total=("uplink_MB_total", "mean"), seeds=("seed", "count"))
    base = float(summary.loc["none", "uplink_MB_per_round"]) if "none" in summary.index else np.nan
    summary["compression_x"] = base / summary["uplink_MB_per_round"]
    summary = summary.reindex([m for m in LABELS if m in summary.index]).reset_index()
    summary.to_csv(FIGS / "e13_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.3))
    cur = pd.concat(curves)
    for method in LABELS:
        sub = cur[cur.method == method]
        if sub.empty:
            continue
        g = sub.groupby(sub.groupby("seed").cumcount()).mean(numeric_only=True)
        ax.plot(g.up_MB, g.test_acc, marker=".", label=LABELS[method])
    ax.set(xscale="log", xlabel="cumulative uplink (MB, 5 clients per round)", ylabel="test accuracy",
           ylim=(0.9, 1.0), title="accuracy vs bytes sent")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    for _, r in summary.iterrows():
        ax2.errorbar(r.uplink_MB_per_round, r.final_acc, yerr=r.acc_std if r.acc_std == r.acc_std else 0,
                     fmt="o", capsize=3)
        ax2.annotate(LABELS[r.method], (r.uplink_MB_per_round, r.final_acc), textcoords="offset points",
                     xytext=(5, 4), fontsize=7)
    pts = summary.sort_values("uplink_MB_per_round")
    front, best = [], -1.0
    for _, r in pts.iterrows():  # Pareto front: no cheaper method is at least as accurate
        if r.final_acc > best:
            front.append(r)
            best = r.final_acc
    if front:
        f = pd.DataFrame(front)
        ax2.plot(f.uplink_MB_per_round, f.final_acc, "--", color="grey", lw=1, label="Pareto front")
    ax2.set(xscale="log", xlabel="uplink MB per round", ylabel="final accuracy (mean ± std, 3 seeds)",
            title="the Pareto front")
    ax2.grid(alpha=0.3, which="both")
    ax2.legend(fontsize=7)
    fig.suptitle("E13: uplink compression on the McMahan CNN (1.66M params), Dirichlet(0.5), 30 rounds")
    fig.tight_layout()
    fig.savefig(FIGS / "e13_compression.png", dpi=150)


if __name__ == "__main__":
    main()
