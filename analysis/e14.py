"""E14 (WS6): gossip learning. Consensus distance vs the graph's spectral gap, and what failure
detection buys when nodes crash.

    python analysis/e14.py   ->  figures/e14_gossip.png, figures/e14_summary.csv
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

TOPOS = ["ring", "torus", "rr4", "complete"]
FAULTS = ["crash_none", "crash_swim_loss5", "crash_swim", "crash_oracle"]


def main() -> None:
    rows, curves = [], []
    for d in RUNS.glob("*_e14_*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if not cfg["name"].startswith("e14_"):
            continue
        _, topo, faults = cfg["name"].split("_", 2)
        meta = json.loads((d / "meta.json").read_text())
        m = pd.read_json(d / "metrics.jsonl", lines=True)
        after = m[m.round_id >= 15]
        det = list((meta.get("detection_s") or {}).values())
        know = list((meta.get("all_know_s") or {}).values())
        rows.append({"topology": topo, "faults": faults, "seed": cfg["seed"], "spectral_gap": meta["spectral_gap"],
                     "final_acc": meta["final_test_acc"], "consensus_last": float(m.consensus_dist.iloc[-1]),
                     "consensus_mean_after_15": float(after.consensus_dist.mean()),
                     "GB_sent": float(m.cum_bytes.iloc[-1]) / 1e9,
                     "detect_s": float(np.mean(det)) if det else np.nan,
                     "all_know_s": float(np.mean(know)) if know else np.nan,
                     "false_positive_members": meta.get("false_positive_members", 0)})
        curves.append(m[["round_id", "consensus_dist", "test_acc"]].assign(topology=topo, faults=faults,
                                                                           seed=cfg["seed"]))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E14 runs")
    FIGS.mkdir(exist_ok=True)
    summary = df.groupby(["topology", "faults"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    summary.to_csv(FIGS / "e14_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))

    cur = pd.concat(curves)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for topo in TOPOS:
        sub = cur[(cur.topology == topo) & (cur.faults == "nofault")]
        if sub.empty:
            continue
        gap = float(df[(df.topology == topo) & (df.faults == "nofault")].spectral_gap.mean())
        g = sub.groupby("round_id").consensus_dist.mean()
        axes[0].plot(g.index, g.values, label=f"{topo} (gap {gap:.2f})")
    axes[0].set(yscale="log", xlabel="round", ylabel="consensus distance (mean ||x_i - x̄||²)",
                title="consensus vs topology")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    nf = summary[summary.faults == "nofault"]
    axes[1].scatter(nf.spectral_gap, nf.consensus_mean_after_15)
    for _, r in nf.iterrows():
        axes[1].annotate(f"{r.topology}\n{r.final_acc * 100:.2f}%", (r.spectral_gap, r.consensus_mean_after_15),
                         textcoords="offset points", xytext=(5, 0), fontsize=8)
    axes[1].set(xscale="log", yscale="log", xlabel="spectral gap 1 - |λ₂(W)|",
                ylabel="mean consensus distance, rounds 15-40", title="the gap sets the consensus error")
    axes[1].grid(alpha=0.3, which="both")
    for f in FAULTS:
        sub = cur[(cur.topology == "torus") & (cur.faults == f)].dropna(subset=["test_acc"])
        if sub.empty:
            continue
        g = sub.groupby("round_id").test_acc.mean()
        axes[2].plot(g.index, g.values, marker=".", label=f.replace("crash_", "detector: "))
    axes[2].axvline(15, color="grey", ls=":", lw=1)
    axes[2].set(xlabel="round", ylabel="test accuracy of the average model", ylim=(0.9, 1.0),
                title="torus, 3 of 16 nodes crash at round 15")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)
    fig.suptitle("E14: gossip learning (D-PSGD) on 16 nodes with SWIM membership, Dirichlet(0.5)")
    fig.tight_layout()
    fig.savefig(FIGS / "e14_gossip.png", dpi=150)


if __name__ == "__main__":
    main()
