"""E3: how do local epochs trade computation for communication?

For each E: rounds, bytes and local epochs (computation) until the test accuracy first reaches
a target. The methodology target, 95% of centralized accuracy, is reached in round 1 on MNIST,
so stricter targets are reported too. For CIFAR (--tag cifar) the targets are 50 / 60 / 65 / 70%
and 95% of the centralized accuracy (the mean of the cifar_e1_centralized runs, if there are any).

    python analysis/e3.py [--tag cifar]  ->  figures/e3_local_epochs.png, figures/e3_summary.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import describe, grid_runs, latest_per_seed, meta, ordered, out_name, parse_args, prefix  # noqa: E402

CENTRALIZED = 0.9930  # MNIST: E1 centralized mean; 95% of it is the methodology's target
MNIST_TARGETS = {"97%": 0.97, "98%": 0.98, "99%": 0.99}
OTHER_TARGETS = {"50%": 0.50, "60%": 0.60, "65%": 0.65, "70%": 0.70}


def centralized_accuracy(tag: str) -> float:
    if not tag:
        return CENTRALIZED
    runs = latest_per_seed(f"{prefix('e1', tag)}_centralized")
    return float(np.mean([meta(d)["final_test_acc"] for d in runs.values()])) if runs else float("nan")


def main(argv: list[str] | None = None) -> None:
    tag = parse_args(__doc__, argv).tag
    central = centralized_accuracy(tag)
    targets = {"95% of central": 0.95 * central} if central == central else {}
    targets.update(MNIST_TARGETS if not tag else OTHER_TARGETS)
    rows, curves, cfg0 = [], [], None
    for r in grid_runs(prefix("e3", tag)):
        split, e = r.parts
        E = int(e[1:])
        cfg0 = cfg0 or r.cfg
        m = r.metrics().dropna(subset=["test_acc"])
        bpr = float((m["bytes_up"] + m["bytes_down"]).mean())
        for tname, t in targets.items():
            hit = m[m["test_acc"] >= t]
            rnd = int(hit["committed_round"].iloc[0]) if len(hit) else np.nan
            rows.append({"split": split, "E": E, "seed": r.seed, "target": tname, "rounds": rnd,
                         "bytes_MB": rnd * bpr / 1e6 if rnd == rnd else np.nan,
                         "local_epochs": rnd * E if rnd == rnd else np.nan,
                         "final_acc": r.meta["final_test_acc"], "run_id": r.meta["run_id"]})
        curves.append(m[["committed_round", "test_acc"]].assign(split=split, E=E, seed=r.seed))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E3 runs")
    out_name("e3", "summary", tag).parent.mkdir(exist_ok=True)
    summary = df.groupby(["split", "target", "E"]).agg(
        rounds=("rounds", "mean"), bytes_MB=("bytes_MB", "mean"), local_epochs=("local_epochs", "mean"),
        reached=("rounds", lambda s: int(s.notna().sum())), seeds=("seed", "count"),
        final_acc=("final_acc", "mean")).reset_index()
    summary.to_csv(out_name("e3", "summary", tag, "csv"), index=False)

    cur = pd.concat(curves)
    splits = ordered(cur.split, ["iid", "2class"])
    fig, axes = plt.subplots(1, len(splits), figsize=(5.5 * len(splits), 4), squeeze=False)
    for ax, split in zip(axes[0], splits, strict=True):
        for E in sorted(cur.E.unique()):
            g = cur[(cur.split == split) & (cur.E == E)].groupby("committed_round")["test_acc"].mean()
            ax.plot(g.index, g.values, marker=".", label=f"E = {E}")
        for t in (OTHER_TARGETS.values() if tag else [0.99]):
            ax.axhline(t, color="grey", ls=":", lw=1)
        ax.set(title=split, xlabel="round (one exchange of the model)")
        if not tag:
            ax.set_ylim(0.9, 1.0)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("test accuracy")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"E3{f' ({tag})' if tag else ''}: more local epochs, fewer rounds "
                 f"({describe(cfg0, epochs=False)}, 3 seeds)")
    fig.tight_layout()
    fig.savefig(out_name("e3", "local_epochs", tag), dpi=150)
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
