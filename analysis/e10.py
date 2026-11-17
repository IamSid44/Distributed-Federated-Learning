"""E10: federated LoRA on Dolly-15k. Held-out perplexity per domain (Dolly category) vs round for
each aggregation rule, communication per round, and the aggregation error of naive A/B averaging.

    python analysis/e10.py [--prefix e10s]   (e10s: 0.5B sweep, e10h: 1.5B headline)
      -> figures/<prefix>_ppl.png, <prefix>_domains.png, <prefix>_comm.png, <prefix>_summary.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, RUNS  # noqa: E402

CATEGORIES = ["brainstorming", "classification", "closed_qa", "creative_writing",
              "general_qa", "information_extraction", "open_qa", "summarization"]
METHODS = ["naive", "ffa", "flora", "flora_het", "full", "central"]
LABEL = {"naive": "naive A/B avg", "ffa": "FFA-LoRA", "flora": "FLoRA", "flora_het": "FLoRA ranks 4/8/16",
         "full": "full FT FedAvg", "central": "centralized LoRA"}
# Fixed categorical order (one hue per method, never cycled).
COLOR = {"naive": "#2a78d6", "ffa": "#eb6834", "flora": "#1baf7a", "flora_het": "#008300",
         "full": "#eda100", "central": "#e87ba4"}
SPLITS = ["dir0.5", "onecat"]


def load(prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    curves, rows = [], []
    for d in sorted(RUNS.glob(f"*_{prefix}_*")):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        name = cfg["name"]
        if not name.startswith(prefix + "_"):
            continue
        split, method = name.removeprefix(prefix + "_").split("_", 1)
        meta = json.loads((d / "meta.json").read_text())
        m = pd.read_json(d / "metrics.jsonl", lines=True)
        m = m.assign(split=split, method=method, seed=int(cfg["seed"]))
        curves.append(m)
        com = m[m.outcome == "commit"]
        row = {"split": split, "method": method, "seed": int(cfg["seed"]), "model": cfg["fedlora"]["model"],
               "ppl_mean": meta["final_ppl_mean"], "ppl_worst": meta["final_ppl_worst"],
               "MB_up_per_round": com.bytes_up.mean() / 1e6, "MB_down_per_round": com.bytes_down.mean() / 1e6,
               "GB_total": meta["cum_bytes"] / 1e9, "wall_h": meta["total_s"] / 3600,
               "peak_mem_gb": meta.get("peak_mem_gb", np.nan), "rougeL": meta.get("rougeL", np.nan)}
        if "agg_error" in com:
            row["agg_error_mean"] = com.agg_error.mean()
        row.update({f"ppl_{c}": meta["final_eval"].get(f"ppl_{c}", np.nan) for c in CATEGORIES})
        rows.append(row)
    if not rows:
        raise SystemExit(f"no finished {prefix} runs under {RUNS}")
    return pd.concat(curves, ignore_index=True), pd.DataFrame(rows)


def order(methods) -> list[str]:
    return [m for m in METHODS if m in set(methods)]


def plot_ppl(cur: pd.DataFrame, prefix: str) -> None:
    ev = cur.dropna(subset=["ppl_mean"])
    central = ev[ev.method == "central"]
    splits = [s for s in SPLITS if s in set(ev.split)] or sorted(set(ev.split) - {"iid"})
    fig, axes = plt.subplots(2, len(splits), figsize=(5.5 * len(splits), 7), squeeze=False, sharex=True)
    for j, split in enumerate(splits):
        sub = pd.concat([ev[ev.split == split], central])
        for i, metric in enumerate(["ppl_mean", "ppl_worst"]):
            ax = axes[i, j]
            for method in order(sub.method):
                g = sub[sub.method == method].groupby("committed_round")[metric].mean()
                ls = "--" if method == "central" else "-"
                ax.plot(g.index, g.values, ls, lw=2, color=COLOR[method], label=LABEL[method], marker="o", ms=4)
            ax.set(title=f"{split}: {'mean over' if i == 0 else 'worst'} domain",
                   ylabel="held-out perplexity", xlabel="round" if i == 1 else None)
            ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"E10 ({prefix}): held-out perplexity per Dolly category vs round")
    fig.tight_layout()
    fig.savefig(FIGS / f"{prefix}_ppl.png", dpi=150)
    plt.close(fig)


def plot_domains(summ: pd.DataFrame, prefix: str) -> None:
    splits = [s for s in SPLITS if s in set(summ.split)]
    if not splits:
        return
    central = summ[summ.method == "central"]
    fig, axes = plt.subplots(1, len(splits), figsize=(7 * len(splits), 4), squeeze=False)
    for j, split in enumerate(splits):
        sub = pd.concat([summ[summ.split == split], central]).groupby("method").mean(numeric_only=True)
        sub = sub.reindex(order(sub.index))
        vals = sub[[f"ppl_{c}" for c in CATEGORIES]].to_numpy()
        ax = axes[0, j]
        im = ax.imshow(vals, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(CATEGORIES)), [c.replace("_", "\n") for c in CATEGORIES], fontsize=7)
        ax.set_yticks(range(len(sub)), [LABEL[m] for m in sub.index], fontsize=8)
        hi = np.nanmax(vals)
        for (r, c), v in np.ndenumerate(vals):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.6 * hi else "#222222")
        ax.set_title(f"{split}: final perplexity per domain")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIGS / f"{prefix}_domains.png", dpi=150)
    plt.close(fig)


def plot_comm(cur: pd.DataFrame, summ: pd.DataFrame, prefix: str) -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    per = summ[summ.method != "central"].groupby("method")[["MB_up_per_round", "MB_down_per_round"]].mean()
    per = per.reindex(order(per.index))
    y = np.arange(len(per))
    ax.barh(y - 0.2, per.MB_up_per_round, height=0.38, color="#2a78d6", label="uplink (cohort total)")
    ax.barh(y + 0.2, per.MB_down_per_round, height=0.38, color="#eb6834", label="downlink (cohort total)")
    ax.set_yticks(y, [LABEL[m] for m in per.index])
    ax.set_xscale("log")
    ax.set(xlabel="MB per round (analytic, bf16 on the wire)", title="communication per round")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    nv = cur[(cur.method == "naive") & cur.agg_error.notna()] if "agg_error" in cur else cur.iloc[:0]
    for split in sorted(set(nv.split)):
        g = nv[nv.split == split].groupby("committed_round").agg_error.mean()
        ax2.plot(g.index, g.values, lw=2, label=split, color="#2a78d6" if split == "dir0.5" else "#eb6834")
    ax2.set(xlabel="round", ylabel="||Σw BA − (Σw B)(Σw A)||_F / ||Σw BA||_F",
            title="naive A/B averaging: aggregation error")
    ax2.grid(alpha=0.25)
    if len(nv):
        ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / f"{prefix}_comm.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="e10s")
    a = ap.parse_args(argv)
    cur, summ = load(a.prefix)
    FIGS.mkdir(exist_ok=True)
    table = summ.groupby(["split", "method"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    table["n_seeds"] = summ.groupby(["split", "method"]).size().to_numpy()
    table.to_csv(FIGS / f"{a.prefix}_summary.csv", index=False)
    cols = ["split", "method", "n_seeds", "ppl_mean", "ppl_worst", "MB_up_per_round", "MB_down_per_round",
            "GB_total", "wall_h"] + [c for c in ("agg_error_mean", "rougeL") if c in table]
    print(table[cols].round(4).to_string(index=False))
    plot_ppl(cur, a.prefix)
    plot_domains(summ, a.prefix)
    plot_comm(cur, summ, a.prefix)
    print(f"figures -> {FIGS}/{a.prefix}_*.png")


if __name__ == "__main__":
    main(sys.argv[1:])
