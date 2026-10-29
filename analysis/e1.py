"""E1: how close does FedAvg get to centralized training, across splits?

Reads the latest run per seed for each E1 config and writes
figures/e1_accuracy.png (mean with min-max band) and figures/e1_summary.csv.

    python analysis/e1.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, latest_per_seed, meta, metrics  # noqa: E402

SERIES = [
    ("e1_centralized", "Centralized", "round_equiv"),
    ("e1_iid", "FedAvg IID", "committed_round"),
    ("e1_dir1.0", "Dirichlet α=1.0", "committed_round"),
    ("e1_dir0.5", "Dirichlet α=0.5", "committed_round"),
    ("e1_dir0.1", "Dirichlet α=0.1", "committed_round"),
    ("e1_2class", "2 classes / worker", "committed_round"),
]


def main() -> None:
    FIGS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rows = []
    for name, label, xcol in SERIES:
        runs = latest_per_seed(name)
        if not runs:
            print(f"skip {name}: no finished runs")
            continue
        curves = []
        for seed, d in runs.items():
            m = metrics(d).dropna(subset=["test_acc"])
            curves.append(m.set_index(xcol)["test_acc"].rename(seed))
            info = meta(d)
            bpr = m["bytes_up"].add(m["bytes_down"]).mean() if "bytes_up" in m else float("nan")
            rows.append({"config": name, "seed": seed, "run_id": info["run_id"],
                         "final_acc": info["final_test_acc"], "bytes_per_round": bpr})
        df = pd.concat(curves, axis=1).sort_index()
        mean = df.mean(axis=1)
        ax.plot(mean.index, mean.values, label=f"{label} (n={df.shape[1]})")
        ax.fill_between(df.index, df.min(axis=1), df.max(axis=1), alpha=0.2)
    ax.set_xlabel("round (centralized: epochs / local epochs)")
    ax.set_ylabel("test accuracy")
    ax.set_title("E1: FedAvg vs centralized, N=5, K=3, E=2")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "e1_accuracy.png", dpi=150)
    summary = pd.DataFrame(rows)
    summary.to_csv(FIGS / "e1_summary.csv", index=False)
    if not summary.empty:
        print(summary.groupby("config")[["final_acc", "bytes_per_round"]].agg(["mean", "min", "max"]))
    print(f"wrote {FIGS / 'e1_accuracy.png'}")


if __name__ == "__main__":
    main()
