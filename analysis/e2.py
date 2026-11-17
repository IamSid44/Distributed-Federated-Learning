"""E2: does sample weighting help, and does FedProx help, under skew?

    python analysis/e2.py [--tag cifar]  ->  figures/e2_weighting_fedprox.png, figures/e2_summary.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import describe, grid_runs, ordered, out_name, parse_args, prefix  # noqa: E402

SPLITS = ["quantity", "dir0.1", "2class"]
VARIANTS = ["weighted", "unweighted", "prox0.01", "prox0.1", "uprox0.01", "uprox0.1"]


def main(argv: list[str] | None = None) -> None:
    tag = parse_args(__doc__, argv).tag
    rows, curves, cfg0 = [], [], None
    for r in grid_runs(prefix("e2", tag)):
        split, variant = r.parts
        cfg0 = cfg0 or r.cfg
        m = r.metrics().dropna(subset=["test_acc"])
        rows.append({"split": split, "variant": variant, "seed": r.seed, "run_id": r.meta["run_id"],
                     "final_acc": r.meta["final_test_acc"], "mean_acc_last5": m["test_acc"].tail(5).mean(),
                     "min_acc_last10": m["test_acc"].tail(10).min()})
        curves.append(m[["committed_round", "test_acc"]].assign(split=split, variant=variant, seed=r.seed))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E2 runs")
    out_name("e2", "summary", tag).parent.mkdir(exist_ok=True)
    summary = df.groupby(["split", "variant"]).agg(
        final_acc=("final_acc", "mean"), final_min=("final_acc", "min"), final_max=("final_acc", "max"),
        last5=("mean_acc_last5", "mean"), worst_last10=("min_acc_last10", "mean"), seeds=("seed", "count")
    ).reset_index()
    summary.to_csv(out_name("e2", "summary", tag, "csv"), index=False)

    cur = pd.concat(curves)
    splits = ordered(cur.split, SPLITS)
    variants = ordered(cur.variant, VARIANTS)
    fig, axes = plt.subplots(1, len(splits), figsize=(5 * len(splits), 4), squeeze=False)
    for ax, split in zip(axes[0], splits, strict=True):
        for variant in variants:
            sub = cur[(cur.split == split) & (cur.variant == variant)]
            if sub.empty:
                continue
            g = sub.groupby("committed_round")["test_acc"]
            mean = g.mean()
            ax.plot(mean.index, mean.values, label=variant)
            ax.fill_between(mean.index, g.min(), g.max(), alpha=0.15)
        ax.set(title=split, xlabel="round")
        if not tag:  # MNIST: all curves live in 0.9-1.0; harder datasets autoscale
            ax.set_ylim(0.9, 1.0)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("test accuracy")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"E2{f' ({tag})' if tag else ''}: sample weighting and FedProx under quantity and label skew "
                 f"({describe(cfg0)}, 3 seeds)")
    fig.tight_layout()
    fig.savefig(out_name("e2", "weighting_fedprox", tag), dpi=150)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
