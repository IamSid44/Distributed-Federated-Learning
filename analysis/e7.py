"""E7: cost of secure aggregation vs group size and dropout rate.

Reads the latest runs/*_e7_secagg_bench/results.json and writes figures/e7_secagg_cost.png
and figures/e7_summary.csv.

    python analysis/e7.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, RUNS  # noqa: E402


def main() -> None:
    runs = sorted(RUNS.glob("*_e7_secagg_bench"))
    if not runs:
        raise SystemExit("no E7 runs; run python -m dfl.secagg.bench first")
    df = pd.DataFrame(json.loads((runs[-1] / "results.json").read_text()))
    g = df.groupby(["n", "drop"]).agg(
        client_s=("client_s", "mean"), server_s=("server_unmask_s", "mean"),
        overhead=("overhead_up", "mean"), dropped=("dropped", "mean")).reset_index()
    FIGS.mkdir(exist_ok=True)
    g.to_csv(FIGS / "e7_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for drop, sub in g.groupby("drop"):
        label = f"{int(100 * drop)}% dropout"
        axes[0].plot(sub["n"], sub["client_s"], marker="o", label=label)
        axes[1].plot(sub["n"], sub["server_s"], marker="o", label=label)
    zero = g[g["drop"] == g["drop"].min()]
    axes[2].plot(zero["n"], 100 * zero["overhead"], marker="o", color="black")
    axes[0].set(title="Per-client compute (all 4 rounds)", xlabel="group size n", ylabel="seconds")
    axes[1].set(title="Server unmasking", xlabel="group size n", ylabel="seconds")
    axes[2].set(title="Client upload overhead vs plain", xlabel="group size n", ylabel="% extra bytes")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    d = int(df["d"].iloc[0])
    fig.suptitle(f"E7: SecAgg cost, d = {d:,} parameters (one process, no network)")
    fig.tight_layout()
    fig.savefig(FIGS / "e7_secagg_cost.png", dpi=150)
    print(g.to_string(index=False))
    print(f"wrote {FIGS / 'e7_secagg_cost.png'} from {runs[-1].name}")


if __name__ == "__main__":
    main()
