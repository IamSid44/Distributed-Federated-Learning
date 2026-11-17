"""E7: cost of secure aggregation vs group size and dropout rate: classic SecAgg (O(n) per
client) vs SecAgg+ (O(log n)) vs plain summation (no masking).

Reads every runs/*_e7_secagg_bench/results.json (rows without a scheme are classic), keeps the
latest row per (scheme, n, drop) at one vector length d (the latest run's, or --d), and writes
figures/e7_secagg_cost.png and figures/e7_summary.csv. SecAgg+ runs whose dropouts left some
neighbourhood below t are counted as failures and left out of the cost curves.

    python -m dfl.secagg.bench --classic --plus --plain --d 100000 --n 10 20 50 100 200 500 1000 \\
        --drop 0 0.1 0.2 --reps 1
    python analysis/e7.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter, ScalarFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, RUNS  # noqa: E402

SCHEMES = {  # fixed categorical order: classic, SecAgg+, plain
    "classic": ("Classic SecAgg (complete graph)", "#2a78d6"),
    "plus": ("SecAgg+ (k = 2⌈log2 n⌉)", "#eb6834"),
    "plain": ("Plain sum (no masking)", "#1baf7a"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(d: int | None) -> pd.DataFrame:
    runs = sorted(RUNS.glob("*_e7_secagg_bench"))
    frames = []
    for order, run in enumerate(runs):
        f = run / "results.json"
        if f.exists():
            df = pd.DataFrame(json.loads(f.read_text()))
            if not df.empty:
                frames.append(df.assign(run=run.name, order=order))
    if not frames:
        raise SystemExit("no E7 runs; run python -m dfl.secagg.bench first")
    df = pd.concat(frames, ignore_index=True)
    defaults = {"scheme": "classic", "ok": True, "error": "", "server_sum_s": 0.0}
    for col, v in defaults.items():
        df[col] = df[col].fillna(v) if col in df else v
    if "server_s" not in df:
        df["server_s"] = np.nan
    df["server_s"] = df["server_s"].fillna(df["server_unmask_s"] + df["server_sum_s"])
    if "client_proto_bytes" not in df:
        df["client_proto_bytes"] = np.nan
    d = d or int(df.loc[df["order"].idxmax(), "d"])
    df = df[df["d"] == d]
    latest = df.groupby(["scheme", "n", "drop"])["order"].transform("max")
    return df[df["order"] == latest]


def slope(sub: pd.DataFrame, col: str) -> float:
    """Log-log slope: 1 means linear growth in n, near 0 logarithmic."""
    s = sub[(sub[col] > 0) & sub[col].notna()]
    if len(s) < 2:
        return float("nan")
    return float(np.polyfit(np.log(s["n"]), np.log(s[col]), 1)[0])


def style(ax, title: str, xlabel: str, ylabel: str, log: bool = True) -> None:
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8, which="major")
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="E7 SecAgg cost plots")
    ap.add_argument("--d", type=int, default=None, help="vector length to plot (default: latest run's)")
    a = ap.parse_args(argv)
    df = load(a.d)
    ok = df[df["ok"].astype(bool)]
    g = ok.groupby(["scheme", "n", "drop"]).agg(
        k=("k", "first") if "k" in ok else ("n", "first"),
        client_s=("client_s", "mean"), client_proto_bytes=("client_proto_bytes", "mean"),
        client_bytes_up=("client_bytes_up", "mean"), server_s=("server_s", "mean"),
        server_unmask_s=("server_unmask_s", "mean"), dropped=("dropped", "mean"),
        reps=("client_s", "size")).reset_index()
    fails = df.groupby(["scheme", "n", "drop"])["ok"].apply(lambda s: int((~s.astype(bool)).sum()))
    g = g.merge(fails.rename("failed").reset_index(), on=["scheme", "n", "drop"], how="outer")
    FIGS.mkdir(exist_ok=True)
    g.sort_values(["scheme", "n", "drop"]).to_csv(FIGS / "e7_summary.csv", index=False)

    d = int(df["d"].iloc[0])
    drop0 = g["drop"].min()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    ax_cpu, ax_bytes, ax_srv, ax_drop = axes.ravel()
    for scheme, (label, color) in SCHEMES.items():
        sub = g[(g["scheme"] == scheme) & (g["drop"] == drop0) & g["client_s"].notna()].sort_values("n")
        if sub.empty:
            continue
        kw = dict(color=color, linewidth=2, marker="o", markersize=5)
        ax_cpu.plot(sub["n"], sub["client_s"], label=f"{label}  slope {slope(sub, 'client_s'):.2f}", **kw)
        if scheme != "plain":
            ax_bytes.plot(sub["n"], sub["client_proto_bytes"] / 1e3,
                          label=f"{label}  slope {slope(sub, 'client_proto_bytes'):.2f}", **kw)
        ax_srv.plot(sub["n"], sub["server_s"], label=label, **kw)
    style(ax_cpu, f"Per-client CPU, all four rounds ({int(100 * drop0)}% dropout)", "group size n",
          "seconds per client")
    style(ax_bytes, "Per-client protocol traffic, excluding the masked vector (plain: 0)", "group size n",
          "kB per client (up + down)")
    style(ax_srv, f"Server: sum + unmask ({int(100 * drop0)}% dropout)", "group size n", "seconds")

    # server time vs dropout at the largest n that classic and SecAgg+ both reached
    both = set(g[g["scheme"] == "classic"]["n"]) & set(g[g["scheme"] == "plus"]["n"])
    n_star = max(both) if both else (g["n"].max() if not g.empty else 0)
    for scheme, (label, color) in SCHEMES.items():
        sub = g[(g["scheme"] == scheme) & (g["n"] == n_star) & g["server_s"].notna()].sort_values("drop")
        if not sub.empty:
            ax_drop.plot(100 * sub["drop"], sub["server_s"], color=color, linewidth=2, marker="o",
                         markersize=5, label=label)
    style(ax_drop, f"Server time vs dropout rate (n = {n_star})", "dropout rate (%)", "seconds", log=False)
    ax_drop.set_yscale("log")
    for ax in axes.ravel():
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, frameon=False, labelcolor=INK)
    n_fail = int(g["failed"].fillna(0).sum())
    fig.suptitle(f"E7: secure aggregation cost, d = {d:,} (one process, no network; "
                 f"log-log slope 1 = linear in n){f'; {n_fail} SecAgg+ runs below t' if n_fail else ''}",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "e7_secagg_cost.png", dpi=150)
    print(g.sort_values(["scheme", "n", "drop"]).to_string(index=False))
    print(f"wrote {FIGS / 'e7_secagg_cost.png'}")


if __name__ == "__main__":
    main()
