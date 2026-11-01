"""E3: how do local epochs trade computation for communication?

For each E: rounds, bytes and local epochs (computation) until the test accuracy first reaches
a target. The methodology target, 95% of centralized accuracy, is reached in round 1 on MNIST,
so stricter targets are reported too.

    python analysis/e3.py   ->  figures/e3_local_epochs.png, figures/e3_summary.csv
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

CENTRALIZED = 0.9930  # E1 centralized mean; 95% of it is the methodology's target
TARGETS = {"95% of central": 0.95 * CENTRALIZED, "97%": 0.97, "98%": 0.98, "99%": 0.99}


def main() -> None:
    rows, curves = [], []
    for d in RUNS.glob("*_e3_*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        _, split, e = cfg["name"].split("_")
        E = int(e[1:])
        meta = json.loads((d / "meta.json").read_text())
        m = pd.read_json(d / "metrics.jsonl", lines=True).dropna(subset=["test_acc"])
        bpr = float((m["bytes_up"] + m["bytes_down"]).mean())
        for tname, t in TARGETS.items():
            hit = m[m["test_acc"] >= t]
            r = int(hit["committed_round"].iloc[0]) if len(hit) else np.nan
            rows.append({"split": split, "E": E, "seed": cfg["seed"], "target": tname, "rounds": r,
                         "bytes_MB": r * bpr / 1e6 if r == r else np.nan, "local_epochs": r * E if r == r else np.nan,
                         "final_acc": meta["final_test_acc"], "run_id": meta["run_id"]})
        curves.append(m[["committed_round", "test_acc"]].assign(split=split, E=E, seed=cfg["seed"]))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E3 runs")
    FIGS.mkdir(exist_ok=True)
    summary = df.groupby(["split", "target", "E"]).agg(
        rounds=("rounds", "mean"), bytes_MB=("bytes_MB", "mean"), local_epochs=("local_epochs", "mean"),
        reached=("rounds", lambda s: int(s.notna().sum())), seeds=("seed", "count"),
        final_acc=("final_acc", "mean")).reset_index()
    summary.to_csv(FIGS / "e3_summary.csv", index=False)

    cur = pd.concat(curves)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, split in zip(axes, ["iid", "2class"], strict=True):
        for E in sorted(cur.E.unique()):
            g = cur[(cur.split == split) & (cur.E == E)].groupby("committed_round")["test_acc"].mean()
            ax.plot(g.index, g.values, marker=".", label=f"E = {E}")
        ax.axhline(0.99, color="grey", ls=":", lw=1)
        ax.set(title=split, xlabel="round (one exchange of the model)", ylim=(0.9, 1.0))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(fontsize=8)
    fig.suptitle("E3: more local epochs, fewer rounds (N=5, K=3, 3 seeds)")
    fig.tight_layout()
    fig.savefig(FIGS / "e3_local_epochs.png", dpi=150)
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
