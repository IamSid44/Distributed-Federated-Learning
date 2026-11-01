"""E8: which defense survives which attack? Heatmaps of final clean accuracy and of backdoor
success (ASR), defense x (attack, malicious fraction).

    python analysis/e8.py   ->  figures/e8_accuracy.png, figures/e8_asr.png, figures/e8_summary.csv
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

DEFENSES = ["fedavg", "median", "trimmed", "krum", "multikrum", "normclip", "fltrust"]
ATTACKS = ["labelflip", "signflip", "backdoor", "alie", "aliez1", "aliez2", "adaptive"]
FRACS = ["f10", "f20", "f30"]


def load(prefix: str = "e8") -> pd.DataFrame:
    rows = []
    for d in RUNS.glob(f"*_{prefix}_*"):
        if not (d / "meta.json").exists():
            continue
        name = yaml.safe_load((d / "config.yaml").read_text())["name"]
        _, defense, attack, frac = name.split("_")
        meta = json.loads((d / "meta.json").read_text())
        m = pd.read_json(d / "metrics.jsonl", lines=True)
        last = m.dropna(subset=["test_acc"]).iloc[-1]
        rows.append({"defense": defense, "attack": attack, "frac": frac, "run_id": meta["run_id"],
                     "acc": float(meta["final_test_acc"]), "diverged": bool(meta.get("diverged", False)),
                     "asr": float(last["asr"]) if "asr" in last else np.nan})
    return pd.DataFrame(rows)


def heatmap(df: pd.DataFrame, value: str, attacks: list[str], title: str, out: Path, cmap: str) -> None:
    cols = [(a, f) for a in attacks for f in FRACS]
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


def main() -> None:
    df = load()
    if df.empty:
        raise SystemExit("no finished E8 runs")
    FIGS.mkdir(exist_ok=True)
    df.sort_values(["defense", "attack", "frac"]).to_csv(FIGS / "e8_summary.csv", index=False)
    heatmap(df, "acc", ATTACKS, "E8: final clean accuracy (20 clients, Dirichlet 0.5)",
            FIGS / "e8_accuracy.png", "viridis")
    heatmap(df, "asr", ["backdoor", "adaptive"], "E8: backdoor success rate (lower is better)",
            FIGS / "e8_asr.png", "magma_r")
    base = df[df.attack == "none"].set_index("defense")["acc"]
    print("clean accuracy with no attacker:")
    print(base.reindex(DEFENSES).round(4).to_string())
    print(f"{len(df)} runs; wrote figures/e8_accuracy.png, figures/e8_asr.png")


if __name__ == "__main__":
    main()
