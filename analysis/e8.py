"""E8: which defense survives which attack? Heatmaps of final clean accuracy and of backdoor
success (ASR), defense x (attack, malicious fraction).

    python analysis/e8.py [--tag cifar]  ->  figures/e8_accuracy.png, figures/e8_asr.png, figures/e8_summary.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, describe, grid_runs, out_name, parse_args, prefix  # noqa: E402

DEFENSES = ["fedavg", "median", "trimmed", "krum", "multikrum", "normclip", "fltrust"]
ATTACKS = ["labelflip", "signflip", "backdoor", "alie", "aliez1", "aliez2", "adaptive"]
FRACS = ["f10", "f20", "f30"]


def load(pfx: str = "e8") -> tuple[pd.DataFrame, dict | None]:
    rows, cfg0 = [], None
    for r in grid_runs(pfx):
        defense, attack, frac = r.parts
        cfg0 = cfg0 or r.cfg
        last = r.metrics().dropna(subset=["test_acc"]).iloc[-1]
        rows.append({"defense": defense, "attack": attack, "frac": frac, "seed": r.seed, "run_id": r.meta["run_id"],
                     "acc": float(r.meta["final_test_acc"]), "diverged": bool(r.meta.get("diverged", False)),
                     "asr": float(last["asr"]) if "asr" in last else np.nan})
    return pd.DataFrame(rows), cfg0


def heatmap(df: pd.DataFrame, value: str, attacks: list[str], title: str, out: Path, cmap: str) -> None:
    fracs = sorted((f for f in df.frac.unique() if f != "f0"), key=lambda f: int(f[1:])) or FRACS
    cols = [(a, f) for a in attacks for f in fracs]
    grid = np.full((len(DEFENSES), len(cols)), np.nan)
    div = np.zeros_like(grid, dtype=bool)
    for i, dfn in enumerate(DEFENSES):
        for j, (a, f) in enumerate(cols):
            hit = df[(df.defense == dfn) & (df.attack == a) & (df.frac == f)]
            if len(hit):
                grid[i, j] = hit[value].mean()
                div[i, j] = bool(hit["diverged"].any())
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(cols), 4.2))
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)), [f"{a}\n{f[1:]}%" for a, f in cols], fontsize=7)
    ax.set_yticks(range(len(DEFENSES)), DEFENSES)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not np.isnan(grid[i, j]):
                label = "div" if div[i, j] else f"{grid[i, j]:.2f}"  # diverged: the model blew up
                ax.text(j, i, label, ha="center", va="center", fontsize=6,
                        color="white" if (grid[i, j] < 0.5) == (cmap == "viridis") else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    tag = parse_args(__doc__, argv).tag
    df, cfg0 = load(prefix("e8", tag))
    if df.empty:
        raise SystemExit("no finished E8 runs")
    FIGS.mkdir(exist_ok=True)
    df.sort_values(["defense", "attack", "frac", "seed"]).to_csv(out_name("e8", "summary", tag, "csv"), index=False)
    sp = cfg0["split"]
    skew = f"Dirichlet {sp['alpha']}" if sp["kind"] == "dirichlet" else sp["kind"]
    where = f"{describe(cfg0, epochs=False)}, {skew}, {df.seed.nunique()} seed(s)"
    heatmap(df, "acc", ATTACKS, f"E8: final clean accuracy ({where})", out_name("e8", "accuracy", tag), "viridis")
    heatmap(df, "asr", ["backdoor", "adaptive"], "E8: backdoor success rate (lower is better)",
            out_name("e8", "asr", tag), "magma_r")
    base = df[df.attack == "none"].groupby("defense")["acc"].mean()
    print("clean accuracy with no attacker:")
    print(base.reindex(DEFENSES).round(4).to_string())
    print(f"{len(df)} runs; wrote {out_name('e8', 'accuracy', tag)}, {out_name('e8', 'asr', tag)}")


if __name__ == "__main__":
    main()
