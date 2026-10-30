"""E6: privacy vs robustness. Backdoor success and clean accuracy against SecAgg group size g,
for median and trimmed mean over group means, with undefended FedAvg as reference.

    python analysis/e6.py   ->  figures/e6_group_size.png, figures/e6_summary.csv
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
    rows = []
    for d in RUNS.glob("*_e6_*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        _, defense, g = cfg["name"].split("_")
        meta = json.loads((d / "meta.json").read_text())
        last = pd.read_json(d / "metrics.jsonl", lines=True).dropna(subset=["test_acc"]).iloc[-1]
        rows.append({"defense": defense, "g": int(g[1:]), "seed": cfg["seed"], "run_id": meta["run_id"],
                     "acc": float(meta["final_test_acc"]), "asr": float(last["asr"])})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E6 runs")
    FIGS.mkdir(exist_ok=True)
    summary = df.groupby(["defense", "g"]).agg(acc=("acc", "mean"), acc_min=("acc", "min"), acc_max=("acc", "max"),
                                              asr=("asr", "mean"), asr_min=("asr", "min"), asr_max=("asr", "max"),
                                              seeds=("seed", "count")).reset_index()
    summary.to_csv(FIGS / "e6_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for defense, sub in summary[summary.defense != "fedavg"].groupby("defense"):
        sub = sub.sort_values("g")
        for ax, col in zip(axes, ["asr", "acc"], strict=True):
            ax.plot(sub["g"], sub[col], marker="o", label=defense)
            ax.fill_between(sub["g"], sub[f"{col}_min"], sub[f"{col}_max"], alpha=0.2)
    ref = summary[summary.defense == "fedavg"]
    for ax, col in zip(axes, ["asr", "acc"], strict=True):
        if len(ref):
            ax.axhline(float(ref[col].iloc[0]), color="black", ls="--", label="FedAvg, no defense")
        ax.set_xlabel("SecAgg group size g (clients per revealed sum)")
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.3)
    axes[0].set(title="Backdoor success (lower is better)", ylabel="attack success rate", ylim=(-0.02, 1.02))
    axes[1].set(title="Clean accuracy", ylabel="test accuracy")
    axes[0].legend(fontsize=8)
    fig.suptitle("E6: privacy vs robustness, 20 clients, 20% backdoor attackers, 3 seeds")
    fig.tight_layout()
    fig.savefig(FIGS / "e6_group_size.png", dpi=150)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
