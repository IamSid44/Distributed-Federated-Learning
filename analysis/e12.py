"""E12: exact vs approximate unlearning of one client. Accuracy, membership-inference AUC on the
forgotten client's canaries, and cost, for original / retrain / exact rollback / FedEraser.

    python analysis/e12.py   ->  figures/e12_unlearning.png, figures/e12_summary.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, RUNS  # noqa: E402

METHODS = ["original", "retrain", "exact", "federaser"]


def main() -> None:
    rows, identical = [], []
    for d in RUNS.glob("*_e12_*"):
        if not (d / "results.json").exists():
            continue
        res = json.loads((d / "results.json").read_text())
        identical.append(res["exact_equals_retrain"])
        for m in METHODS:
            r = res[m]
            rows.append({"method": m, "seed": res["seed"], "test_acc": r["test_acc"], "mia_auc": r["mia_auc"],
                         "forget_fit": r["forget_fit"], "wall_s": r["wall_s"],
                         "client_samples": r.get("client_samples", np.nan),
                         "server_steps": r.get("server_steps", np.nan)})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E12 runs")
    FIGS.mkdir(exist_ok=True)
    summary = df.groupby("method", sort=False).agg(
        test_acc=("test_acc", "mean"), mia_auc=("mia_auc", "mean"), mia_auc_std=("mia_auc", "std"),
        forget_fit=("forget_fit", "mean"), wall_s=("wall_s", "mean"), client_samples=("client_samples", "mean"),
        server_steps=("server_steps", "mean"), seeds=("seed", "count")).reindex(METHODS).reset_index()
    retrain = float(summary.set_index("method").loc["retrain", "client_samples"])
    summary["cost_vs_retrain"] = summary["client_samples"] / retrain
    summary.to_csv(FIGS / "e12_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"exact rollback == full retrain, bit for bit: {sum(identical)}/{len(identical)} seeds")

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
    fig.suptitle(f"E12: unlearning a canary client (joins round 10 of 30; {len(identical)} seeds; "
                 f"exact rollback == retrain bit for bit in {sum(identical)}/{len(identical)})")
    fig.tight_layout()
    fig.savefig(FIGS / "e12_unlearning.png", dpi=150)


if __name__ == "__main__":
    main()
