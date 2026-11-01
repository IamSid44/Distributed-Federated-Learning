"""E2: does sample weighting help, and does FedProx help, under skew?

    python analysis/e2.py   ->  figures/e2_weighting_fedprox.png, figures/e2_summary.csv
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

SPLITS = ["quantity", "dir0.1", "2class"]
VARIANTS = ["weighted", "unweighted", "prox0.01", "prox0.1"]


def main() -> None:
    rows, curves = [], []
    for d in RUNS.glob("*_e2_*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if not cfg["name"].startswith("e2_"):  # e3 runs with E=2 match the glob too
            continue
        _, split, variant = cfg["name"].split("_")
        meta = json.loads((d / "meta.json").read_text())
        m = pd.read_json(d / "metrics.jsonl", lines=True).dropna(subset=["test_acc"])
        rows.append({"split": split, "variant": variant, "seed": cfg["seed"], "run_id": meta["run_id"],
                     "final_acc": meta["final_test_acc"], "mean_acc_last5": m["test_acc"].tail(5).mean(),
                     "min_acc_last10": m["test_acc"].tail(10).min()})
        c = m[["committed_round", "test_acc"]].assign(split=split, variant=variant, seed=cfg["seed"])
        curves.append(c)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E2 runs")
    FIGS.mkdir(exist_ok=True)
    summary = df.groupby(["split", "variant"]).agg(
        final_acc=("final_acc", "mean"), final_min=("final_acc", "min"), final_max=("final_acc", "max"),
        last5=("mean_acc_last5", "mean"), worst_last10=("min_acc_last10", "mean"), seeds=("seed", "count")
    ).reset_index()
    summary.to_csv(FIGS / "e2_summary.csv", index=False)

    cur = pd.concat(curves)
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(15, 4))
    for ax, split in zip(axes, SPLITS, strict=True):
        for variant in VARIANTS:
            sub = cur[(cur.split == split) & (cur.variant == variant)]
            if sub.empty:
                continue
            g = sub.groupby("committed_round")["test_acc"]
            mean = g.mean()
            ax.plot(mean.index, mean.values, label=variant)
            ax.fill_between(mean.index, g.min(), g.max(), alpha=0.15)
        ax.set(title=split, xlabel="round", ylim=(0.9, 1.0))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(fontsize=8)
    fig.suptitle("E2: sample weighting and FedProx under quantity and label skew (N=5, K=3, E=2, 3 seeds)")
    fig.tight_layout()
    fig.savefig(FIGS / "e2_weighting_fedprox.png", dpi=150)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
