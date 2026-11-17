"""E11: async FedBuff vs sync FedAvg under stragglers, dropout and a crash. Accuracy against simulated wall
clock, time to target accuracy, bytes, lost updates and the staleness histogram of the async runs.

Run names are e11_<method>_<cond>: method in sync, sync_os, async_b10, async_b5 (+ the _dp variants with
central DP), cond clean | faulty (10% of jobs lost, one client crashes). Older runs named e11_<method> count
as clean.

    python analysis/e11.py   ->  figures/e11_async_vs_sync.png, figures/e11_summary.csv
                                 figures/e11_deploy.png, figures/e11_deploy_summary.csv (real processes:
                                 python -m dfl.deploy.experiments e11, runs e11dep_<sync|async>_s<seed>)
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

METHODS = ["sync", "sync_os", "async_b10", "async_b5", "sync_dp", "async_b10_dp"]
CONDS = ["clean", "faulty"]
TARGETS = [0.97, 0.98]


def split_name(name: str) -> tuple[str, str]:
    """'e11_async_b10_faulty' -> ('async_b10', 'faulty'); no condition suffix means clean."""
    rest = name.removeprefix("e11_")
    head, _, tail = rest.rpartition("_")
    return (head, tail) if tail in CONDS else (rest, "clean")


def emulated() -> bool:
    """The emulation grid (simulated clock). False if no run has finished."""
    rows, curves, hists = [], [], {}
    for d in RUNS.glob("*_e11_*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if not cfg["name"].startswith("e11_"):
            continue
        method, cond = split_name(cfg["name"])
        meta = json.loads((d / "meta.json").read_text())
        m = pd.read_json(d / "metrics.jsonl", lines=True)
        ev = m.dropna(subset=["test_acc"])
        commits = m[m["outcome"] == "commit"] if "outcome" in m else m
        row = {"method": method, "cond": cond, "seed": cfg["seed"], "final_acc": meta["final_test_acc"],
               "sim_time_s": float(m["sim_clock_s"].iloc[-1]), "server_steps": int(meta["committed"]),
               "stalled": bool(meta.get("stalled", False)),
               "GB": float(m["cum_bytes"].iloc[-1]) / 1e9,
               "lost_updates": float(m["dropped"].sum()) if "dropped" in m else 0.0,
               "aborted_rounds": float((m["outcome"] == "abort").sum()) if "outcome" in m else 0.0,
               "clients_per_step": float(commits["accepted"].mean()) if len(commits) else float("nan")}
        for t in TARGETS:
            hit = ev[ev["test_acc"] >= t]
            row[f"time_to_{t:.0%}"] = float(hit["sim_clock_s"].iloc[0]) if len(hit) else np.nan
        if "staleness" in m:
            st = [x for x in m["staleness"].tolist() if isinstance(x, list)]
            row["staleness_mean"] = float(np.concatenate(st).mean()) if st else np.nan
            h = np.array(meta.get("staleness_hist", []))
            key = (method, cond)
            hists[key] = hists.get(key, np.zeros(0))
            n = max(len(h), len(hists[key]))
            hists[key] = np.pad(hists[key], (0, n - len(hists[key]))) + np.pad(h, (0, n - len(h)))
        rows.append(row)
        curves.append(ev[["sim_clock_s", "test_acc"]].assign(method=method, cond=cond, seed=cfg["seed"]))
    df = pd.DataFrame(rows)
    if df.empty:
        return False
    FIGS.mkdir(exist_ok=True)
    summary = df.groupby(["cond", "method"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    summary["n_seeds"] = df.groupby(["cond", "method"]).size().to_numpy()
    summary["method"] = pd.Categorical(summary["method"], METHODS + sorted(set(summary["method"]) - set(METHODS)))
    summary["cond"] = pd.Categorical(summary["cond"], CONDS)
    summary = summary.sort_values(["cond", "method"])
    summary.to_csv(FIGS / "e11_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))

    cur = pd.concat(curves)
    conds = [c for c in CONDS if c in set(cur.cond)]
    fig, axes = plt.subplots(2, len(conds), figsize=(6.2 * len(conds), 7.4), squeeze=False)
    for j, cond in enumerate(conds):
        ax, ax2 = axes[0, j], axes[1, j]
        for method in METHODS:
            sub = cur[(cur.method == method) & (cur.cond == cond)]
            if sub.empty:
                continue
            grid = np.linspace(0, sub.sim_clock_s.max(), 200)
            ys = [np.interp(grid, s.sim_clock_s, s.test_acc, left=np.nan) for _, s in sub.groupby("seed")]
            ax.plot(grid, np.nanmean(ys, axis=0), label=method, ls="--" if method.endswith("_dp") else "-")
        for t in TARGETS:
            ax.axhline(t, color="grey", ls=":", lw=1)
        ax.set(xlabel="simulated wall clock (s)", ylabel="test accuracy (mean over seeds)", ylim=(0.9, 1.0),
               title=f"{cond}: accuracy vs time, 20 clients, 8 stragglers")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        for k, method in enumerate(["async_b10", "async_b5"]):
            h = hists.get((method, cond))
            if h is not None and h.sum() > 0:
                ax2.bar(np.arange(len(h)) + (k - 0.5) * 0.4, h / h.sum(), width=0.4, label=method)
        ax2.set(xlabel="staleness τ (server steps during training)", ylabel="fraction of updates",
                title=f"{cond}: async staleness")
        ax2.legend(fontsize=8)
    fig.suptitle("E11: async FedBuff vs sync FedAvg under the same speed and fault profile")
    fig.tight_layout()
    fig.savefig(FIGS / "e11_async_vs_sync.png", dpi=150)
    plt.close(fig)
    return True


def deployed() -> bool:
    """The same comparison as real processes through Raft: accuracy against wall clock."""
    rows, curves = [], []
    for d in RUNS.glob("*_e11dep_*_deploy_*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        mode = "async" if cfg["async"]["enabled"] else "sync"
        m = pd.read_json(d / "metrics.jsonl", lines=True)
        if "outcome" in m:
            m = m[m["outcome"] == "commit"]
        m = m.dropna(subset=["test_acc"]) if "test_acc" in m else m.iloc[:0]
        if m.empty:
            continue
        row = {"mode": mode, "seed": cfg["seed"], "final_acc": float(m.test_acc.iloc[-1]),
               "wall_s": float(m.wall_clock_s.iloc[-1]), "server_steps": len(m)}
        for t in TARGETS:
            hit = m[m.test_acc >= t]
            row[f"time_to_{t:.0%}"] = float(hit.wall_clock_s.iloc[0]) if len(hit) else np.nan
        rows.append(row)
        curves.append(m[["wall_clock_s", "test_acc"]].assign(mode=mode, seed=cfg["seed"]))
    if not rows:
        return False
    FIGS.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    summary = df.groupby("mode").mean(numeric_only=True).drop(columns="seed").reset_index()
    summary.to_csv(FIGS / "e11_deploy_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    cur = pd.concat(curves)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for mode, color in (("sync", "tab:blue"), ("async", "tab:red")):
        for i, (_, s) in enumerate(cur[cur["mode"] == mode].groupby("seed")):
            ax.plot(s.wall_clock_s, s.test_acc, color=color, alpha=0.7, label=mode if i == 0 else None)
    for t in TARGETS:
        ax.axhline(t, color="grey", ls=":", lw=1)
    ax.set(xlabel="wall clock (s), 10 client processes + 3 Raft replicas", ylabel="test accuracy",
           ylim=(0.9, 1.0), title="E11 deployed: sync FedAvg vs async FedBuff (4 stragglers), 3 seeds")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "e11_deploy.png", dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    emu, dep = emulated(), deployed()  # either may be missing; both are written when present
    if not (emu or dep):
        raise SystemExit("no finished E11 runs (e11_* emulation grid, e11dep_* deployments)")


if __name__ == "__main__":
    main()
