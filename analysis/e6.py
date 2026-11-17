"""E6: privacy vs robustness. Backdoor success and clean accuracy against SecAgg group size g,
for median, trimmed mean and Krum over group sums, with undefended FedAvg as reference.

Why larger g hurts: a group of g clients is poisoned if it holds at least one attacker, so a fraction
1 - (1-f)^g of the groups is poisoned (f = 0.2, g = 5: 67%). Median / trimmed mean need a minority of
poisoned inputs, and Krum needs n_groups > 2f' + 2 with f' the number of poisoned groups. The ASR panel
shows the predicted poisoned-group fraction next to the measured ASR, and marks the (defense, g) cells
where Krum's condition fails. If the run logged `poisoned_groups` and `groups` per round the measured
poisoned-group fraction is drawn too; otherwise only the expected value is used.

    python analysis/e6.py [--tag cifar]  ->  figures/e6_group_size.png, figures/e6_summary.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import describe, grid_runs, out_name, parse_args, prefix  # noqa: E402


def poisoned_fraction(f: float, g: int) -> float:
    """Probability that a group of g clients contains at least one attacker (each client one w.p. f)."""
    return 1.0 - (1.0 - f) ** max(g, 1)


def krum_feasible(n_groups: float, f: float, g: int) -> bool:
    """Krum's condition n > 2f' + 2 with f' = expected number of poisoned groups."""
    return n_groups > 2 * n_groups * poisoned_fraction(f, g) + 2


def main(argv: list[str] | None = None) -> None:
    tag = parse_args(__doc__, argv).tag
    rows, cfg0 = [], None
    for r in grid_runs(prefix("e6", tag)):
        defense, g = r.parts[0], int(r.parts[1][1:])
        cfg0 = cfg0 or r.cfg
        m = r.metrics()
        last = m.dropna(subset=["test_acc"]).iloc[-1]
        committed = m[m["outcome"] != "abort"] if "outcome" in m else m
        accepted = float(committed["accepted"].mean()) if "accepted" in committed else float(r.cfg["clients"]["n"])
        n_groups = accepted if g <= 1 else max(1.0, accepted // g)
        meas = float("nan")
        if {"poisoned_groups", "groups"} <= set(m.columns) and m["groups"].fillna(0).sum() > 0:
            meas = float(m["poisoned_groups"].fillna(0).sum() / m["groups"].fillna(0).sum())
        f = float(r.cfg["attack"]["fraction"])
        rows.append({"defense": defense, "g": g, "f": f, "seed": r.seed, "run_id": r.meta["run_id"],
                     "acc": float(r.meta["final_test_acc"]), "asr": float(last["asr"]) if "asr" in last else np.nan,
                     "n_groups": n_groups, "poisoned_pred": poisoned_fraction(f, g), "poisoned_meas": meas,
                     "krum_ok": krum_feasible(n_groups, f, g)})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E6 runs")
    out_name("e6", "summary", tag).parent.mkdir(exist_ok=True)
    summary = df.groupby(["defense", "f", "g"]).agg(
        acc=("acc", "mean"), acc_min=("acc", "min"), acc_max=("acc", "max"),
        asr=("asr", "mean"), asr_min=("asr", "min"), asr_max=("asr", "max"),
        n_groups=("n_groups", "mean"), poisoned_pred=("poisoned_pred", "mean"),
        poisoned_meas=("poisoned_meas", "mean"), krum_ok=("krum_ok", "all"), seeds=("seed", "count")).reset_index()
    summary.to_csv(out_name("e6", "summary", tag, "csv"), index=False)

    fs = sorted(summary.f.unique())
    fig, axes = plt.subplots(len(fs), 2, figsize=(10, 4 * len(fs)), squeeze=False)
    colors = {d: f"C{i}" for i, d in enumerate(sorted(summary.defense.unique()))}
    for row, f in zip(axes, fs, strict=True):
        sf = summary[summary.f == f]
        for defense, sub in sf[sf.defense != "fedavg"].groupby("defense"):
            sub = sub.sort_values("g")
            for ax, col in zip(row, ["asr", "acc"], strict=True):
                ax.plot(sub["g"], sub[col], marker="o", color=colors[defense], label=defense)
                ax.fill_between(sub["g"], sub[f"{col}_min"], sub[f"{col}_max"], color=colors[defense], alpha=0.15)
            if defense == "krum":  # where n_groups <= 2f' + 2 Krum's guarantee is gone
                bad = sub[~sub.krum_ok]
                row[0].scatter(bad["g"], bad["asr"], marker="X", s=90, color="red", zorder=5,
                               label="Krum: n_groups <= 2f'+2")
        gs = np.array(sorted(sf.g.unique()))
        row[0].plot(gs, [poisoned_fraction(f, int(g)) for g in gs], "k:", label="predicted poisoned groups 1-(1-f)^g")
        meas = sf.groupby("g")["poisoned_meas"].mean().dropna()
        if len(meas):
            row[0].plot(meas.index, meas.values, "k^", label="measured poisoned groups")
        ref = sf[sf.defense == "fedavg"]
        for ax, col in zip(row, ["asr", "acc"], strict=True):
            if len(ref):
                ax.axhline(float(ref[col].iloc[0]), color="black", ls="--", label="FedAvg, no defense")
            ax.set_xlabel("SecAgg group size g (clients per revealed sum)")
            ax.set_xscale("log", base=2)
            ax.grid(alpha=0.3)
        row[0].set(title=f"Backdoor success, f = {f:g} (lower is better)", ylabel="attack success rate",
                   ylim=(-0.02, 1.02))
        row[1].set(title=f"Clean accuracy, f = {f:g}", ylabel="test accuracy")
        row[0].legend(fontsize=7)
    fig.suptitle(f"E6{f' ({tag})' if tag else ''}: privacy vs robustness, {describe(cfg0, epochs=False)}, "
                 f"backdoor attackers, 3 seeds")
    fig.tight_layout()
    fig.savefig(out_name("e6", "group_size", tag), dpi=150)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
