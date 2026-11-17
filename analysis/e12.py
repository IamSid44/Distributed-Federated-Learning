"""E12: exact vs approximate unlearning of one client. Per setting (join round, local epochs, FedEraser
spacing): test accuracy, membership-inference AUC on the forgotten client's canaries, client samples and
server steps each method needs, and whether exact rollback reproduces the full retrain bit for bit.

Reads runs named e12_<variant>_... written by `python -m dfl.grid experiments/e12/grid.yaml --runner unlearning`
(each has results.json).

    python analysis/e12.py  ->  figures/e12_summary.csv, figures/e12_unlearning.png   (the default point,
                                                     variant `base`: join 10, E = 2, dt = 2)
                                figures/e12_variants.csv, figures/e12_variants.png  (every variant)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, grid_runs, ordered  # noqa: E402

METHODS = ["original", "retrain", "exact", "federaser"]
VARIANTS = ["base", "join5", "join20", "e1", "e4", "dt1", "dt4"]
COLORS = {"original": "#999999", "retrain": "#2a78d6", "exact": "#1baf7a", "federaser": "#eb6834"}


def load() -> pd.DataFrame:
    rows = []
    for r in grid_runs("e12"):
        f = r.dir / "results.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        variant = "_".join(r.parts)
        for m in METHODS:
            x = res[m]
            rows.append({"variant": variant, "seed": r.seed, "method": m, "test_acc": x["test_acc"],
                         "mia_auc": x["mia_auc"], "forget_fit": x["forget_fit"], "wall_s": x["wall_s"],
                         "client_samples": x.get("client_samples", np.nan),
                         "server_steps": x.get("server_steps", np.nan),
                         "exact_equals_retrain": res["exact_equals_retrain"], "join": res["join"],
                         "local_epochs": res.get("local_epochs", 2), "dt": res["dt"],
                         "stored_MB": res["stored_bytes"] / 1e6})
    return pd.DataFrame(rows)


def main() -> None:
    df = load()
    if df.empty:
        raise SystemExit("no finished E12 runs")
    FIGS.mkdir(exist_ok=True)
    summary = (df.groupby(["variant", "method"])
               .agg(join=("join", "first"), local_epochs=("local_epochs", "first"), dt=("dt", "first"),
                    test_acc=("test_acc", "mean"), mia_auc=("mia_auc", "mean"), forget_fit=("forget_fit", "mean"),
                    wall_s=("wall_s", "mean"), client_samples=("client_samples", "mean"),
                    server_steps=("server_steps", "mean"), stored_MB=("stored_MB", "mean"),
                    exact_equals_retrain=("exact_equals_retrain", "mean"), seeds=("seed", "nunique"))
               .reset_index())
    summary["method"] = pd.Categorical(summary["method"], METHODS)
    summary["variant"] = pd.Categorical(summary["variant"], ordered(summary["variant"], VARIANTS))
    summary = summary.sort_values(["variant", "method"])
    summary.to_csv(FIGS / "e12_variants.csv", index=False)
    print(summary.round(3).to_string(index=False))

    variants = [v for v in summary["variant"].cat.categories if v in set(df.variant)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    x = np.arange(len(variants))
    w = 0.2
    for ax, col, title in ((axes[0], "mia_auc", "MIA AUC on the forgotten data (0.5 = forgotten)"),
                           (axes[1], "client_samples", "client samples needed (log)")):
        for k, m in enumerate(METHODS):
            if col == "client_samples" and m == "original":
                continue
            vals = [summary[(summary.variant == v) & (summary.method == m)][col].mean() for v in variants]
            ax.bar(x + (k - 1.5) * w, vals, w, label=m, color=COLORS[m])
        ax.set_xticks(x, variants)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    axes[0].axhline(0.5, color="black", ls=":", lw=1)
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=8)
    # accuracy gap of each method to the gold-standard retrain, per variant
    for k, m in enumerate(["exact", "federaser", "original"]):
        gap = [summary[(summary.variant == v) & (summary.method == m)].test_acc.mean()
               - summary[(summary.variant == v) & (summary.method == "retrain")].test_acc.mean() for v in variants]
        axes[2].bar(x + (k - 1) * 0.25, gap, 0.25, label=m, color=COLORS[m])
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_xticks(x, variants)
    axes[2].set_title("test accuracy minus full retrain")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3, axis="y")
    eq = df.drop_duplicates(["variant", "seed"]).exact_equals_retrain.mean()
    fig.suptitle(f"E12: unlearning one client; exact rollback == retrain bit for bit in {eq:.0%} of runs")
    fig.tight_layout()
    fig.savefig(FIGS / "e12_variants.png", dpi=150)
    plt.close(fig)
    default_point(df[df.variant == "base"])


def default_point(df: pd.DataFrame) -> None:
    """Per method at the default setting: accuracy, MIA, cost relative to a full retrain (e12_summary.csv)."""
    if df.empty:
        return
    summary = df.groupby("method", sort=False).agg(
        test_acc=("test_acc", "mean"), mia_auc=("mia_auc", "mean"), mia_auc_std=("mia_auc", "std"),
        forget_fit=("forget_fit", "mean"), wall_s=("wall_s", "mean"), client_samples=("client_samples", "mean"),
        server_steps=("server_steps", "mean"), seeds=("seed", "count")).reindex(METHODS).reset_index()
    retrain = float(summary.set_index("method").loc["retrain", "client_samples"])
    summary["cost_vs_retrain"] = summary["client_samples"] / retrain
    summary.to_csv(FIGS / "e12_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    same = df.drop_duplicates("seed")["exact_equals_retrain"]
    print(f"exact rollback == full retrain, bit for bit: {int(same.sum())}/{len(same)} seeds")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    x = np.arange(len(METHODS))
    axes[0].bar(x, summary.mia_auc, yerr=summary.mia_auc_std.fillna(0), capsize=3, color="tab:red")
    axes[0].axhline(0.5, color="grey", ls=":", lw=1)
    axes[0].set(title="membership inference on the forgotten client", ylabel="AUC (0.5 = forgotten)",
                ylim=(0.4, max(0.8, float(summary.mia_auc.max()) + 0.05)))
    axes[1].bar(x, summary.test_acc * 100, color="tab:blue")
    axes[1].set(title="test accuracy", ylabel="%", ylim=(float(summary.test_acc.min()) * 100 - 1, 100))
    axes[2].bar(x[1:], summary.cost_vs_retrain[1:], color="tab:green")
    axes[2].set(title="client training cost of unlearning", ylabel="relative to full retrain")
    for ax in axes:
        ax.set_xticks(x, METHODS, rotation=20)
        ax.grid(alpha=0.3, axis="y")
    join = int(df["join"].iloc[0])
    fig.suptitle(f"E12: unlearning a canary client (joins round {join}; {len(same)} seeds; "
                 f"exact rollback == retrain bit for bit in {int(same.sum())}/{len(same)})")
    fig.tight_layout()
    fig.savefig(FIGS / "e12_unlearning.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
