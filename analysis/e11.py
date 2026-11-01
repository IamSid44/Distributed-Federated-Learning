"""E11: async FedBuff vs sync FedAvg under stragglers. Accuracy against simulated wall clock,
time to target accuracy, and the staleness histogram of the async runs.

    python analysis/e11.py   ->  figures/e11_async_vs_sync.png, figures/e11_summary.csv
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

METHODS = ["sync", "sync_os", "async_b10", "async_b5"]
TARGETS = [0.97, 0.98]


def main() -> None:
    rows, curves, hists = [], [], {}
    for d in RUNS.glob("*_e11_*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if not cfg["name"].startswith("e11_"):
            continue
        method = cfg["name"].removeprefix("e11_")
        meta = json.loads((d / "meta.json").read_text())
        m = pd.read_json(d / "metrics.jsonl", lines=True)
        ev = m.dropna(subset=["test_acc"])
        row = {"method": method, "seed": cfg["seed"], "final_acc": meta["final_test_acc"],
               "sim_time_s": float(m["sim_clock_s"].iloc[-1]), "server_steps": int(meta["committed"]),
               "GB": float(m["cum_bytes"].iloc[-1]) / 1e9}
        for t in TARGETS:
            hit = ev[ev["test_acc"] >= t]
            row[f"time_to_{t:.0%}"] = float(hit["sim_clock_s"].iloc[0]) if len(hit) else np.nan
        if "staleness_mean" in m:
            row["staleness_mean"] = float(np.concatenate(m["staleness"].tolist()).mean())
            h = np.array(meta.get("staleness_hist", []))
            hists[method] = hists.get(method, np.zeros(0))
            n = max(len(h), len(hists[method]))
            hists[method] = np.pad(hists[method], (0, n - len(hists[method]))) + np.pad(h, (0, n - len(h)))
        rows.append(row)
        curves.append(ev[["sim_clock_s", "test_acc"]].assign(method=method, seed=cfg["seed"]))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E11 runs")
    FIGS.mkdir(exist_ok=True)
    summary = df.groupby("method").mean(numeric_only=True).drop(columns="seed")
    summary = summary.reindex([m for m in METHODS if m in summary.index]).reset_index()
    summary.to_csv(FIGS / "e11_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))

    cur = pd.concat(curves)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for method in METHODS:
        sub = cur[cur.method == method]
        if sub.empty:
            continue
        grid = np.linspace(0, sub.sim_clock_s.max(), 200)
        ys = [np.interp(grid, s.sim_clock_s, s.test_acc, left=np.nan) for _, s in sub.groupby("seed")]
        ax.plot(grid, np.nanmean(ys, axis=0), label=method)
    for t in TARGETS:
        ax.axhline(t, color="grey", ls=":", lw=1)
    ax.set(xlabel="simulated wall clock (s)", ylabel="test accuracy (mean of 3 seeds)", ylim=(0.9, 1.0),
           title="accuracy vs time, 20 clients, 8 stragglers")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    for method, h in hists.items():
        ax2.bar(np.arange(len(h)) + (0.2 if method == "async_b5" else -0.2), h / h.sum(), width=0.4, label=method)
    ax2.set(xlabel="staleness τ (server steps during training)", ylabel="fraction of updates",
            title="async staleness")
    ax2.legend(fontsize=8)
    fig.suptitle("E11: async FedBuff vs sync FedAvg under the same speed profile")
    fig.tight_layout()
    fig.savefig(FIGS / "e11_async_vs_sync.png", dpi=150)


if __name__ == "__main__":
    main()
