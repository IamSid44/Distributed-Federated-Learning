"""E1: how close does FedAvg get to centralized training, across splits?

Reads the latest run per seed for each E1 config and writes
figures/e1_accuracy.png (mean with min-max band) and figures/e1_summary.csv.
With --tag cifar / femnist the same for the CIFAR-10 / FEMNIST grids (figures/cifar_e1_*.png).

    python analysis/e1.py [--tag cifar]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import describe, latest_per_seed, meta, metrics, out_name, parse_args, prefix  # noqa: E402

# (name suffix, label, x column)
SERIES = [
    ("centralized", "Centralized", "round_equiv"),
    ("iid", "FedAvg IID", "committed_round"),
    ("dir1.0", "Dirichlet α=1.0", "committed_round"),
    ("dir0.5", "Dirichlet α=0.5", "committed_round"),
    ("dir0.1", "Dirichlet α=0.1", "committed_round"),
    ("2class", "2 classes / worker", "committed_round"),
    ("natural", "natural (one writer / client)", "committed_round"),
]


def passes_per_round(cfg: dict) -> float:
    """Epochs of the whole training set one FedAvg round is worth: E * cohort / N."""
    n = int(cfg["clients"]["n"])
    cohort = int(cfg["round"].get("cohort_size") or n)
    return int(cfg["train"]["local_epochs"]) * min(cohort, n) / n


def federated_config(pfx: str) -> dict | None:
    for suffix, _, xcol in SERIES:
        if xcol == "committed_round":
            runs = latest_per_seed(f"{pfx}_{suffix}")
            if runs:
                return yaml.safe_load((next(iter(runs.values())) / "config.yaml").read_text())
    return None


def main(argv: list[str] | None = None) -> None:
    tag = parse_args(__doc__, argv).tag
    pfx = prefix("e1", tag)
    out_name("e1", "accuracy", tag).parent.mkdir(exist_ok=True)
    fed_cfg = federated_config(pfx)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rows = []
    for suffix, label, xcol in SERIES:
        name = f"{pfx}_{suffix}"
        runs = latest_per_seed(name)
        if not runs:
            print(f"skip {name}: no finished runs")
            continue
        curves = []
        for seed, d in runs.items():
            m = metrics(d).dropna(subset=["test_acc"])
            x = xcol
            if xcol == "round_equiv":
                # centralized: express the x axis in FedAvg rounds that give each sample the same number of
                # passes (identity on MNIST, where E_c = E and every client takes part)
                cfg = yaml.safe_load((d / "config.yaml").read_text())
                epochs = m["round_equiv"] * int(cfg["train"]["local_epochs"])
                m = m.assign(fed_round=epochs / (passes_per_round(fed_cfg) if fed_cfg else 1.0))
                x = "fed_round"
            curves.append(m.set_index(x)["test_acc"].rename(seed))
            info = meta(d)
            bpr = m["bytes_up"].add(m["bytes_down"]).mean() if "bytes_up" in m else float("nan")
            rows.append({"config": name, "seed": seed, "run_id": info["run_id"],
                         "final_acc": info["final_test_acc"], "bytes_per_round": bpr})
        df = pd.concat(curves, axis=1).sort_index()
        mean = df.mean(axis=1)
        ax.plot(mean.index, mean.values, label=f"{label} (n={df.shape[1]})")
        ax.fill_between(df.index, df.min(axis=1), df.max(axis=1), alpha=0.2)
    ax.set_xlabel("round (centralized: epochs scaled to the same number of data passes)")
    ax.set_ylabel("test accuracy")
    ax.set_title(f"E1{f' ({tag})' if tag else ''}: FedAvg vs centralized, "
                 f"{describe(fed_cfg) if fed_cfg else 'no federated runs'}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_name("e1", "accuracy", tag), dpi=150)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_name("e1", "summary", tag, "csv"), index=False)
    if not summary.empty:
        print(summary.groupby("config")[["final_acc", "bytes_per_round"]].agg(["mean", "min", "max"]))
    print(f"wrote {out_name('e1', 'accuracy', tag)}")


if __name__ == "__main__":
    main()
