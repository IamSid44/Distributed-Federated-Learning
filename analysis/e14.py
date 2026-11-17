"""E14: coordinator-free learning (gossip / D-PSGD) and SWIM membership.

Reads finished runs named e14_topo_*, e14_churn_*, e14_crash_* (python -m dfl.gossip.run) and e14_swim*
(python -m dfl.gossip.swim_sim) and writes, under figures/:

  e14_acc_vs_msgs.png       mean-model test accuracy vs messages sent per node, per topology, one panel per N
  e14_consensus.png         consensus distance (1/n) sum ||x_i - x_bar||^2 vs step (log scale)
  e14_gap_vs_conv.png       spectral gap of W vs steps to reach a target accuracy, and vs final accuracy
  e14_summary.csv           per (topology, N, mode): gap, final accuracy (mean model and sampled nodes), msgs, bytes
  e14_churn.png / .csv      final accuracy vs churn level per topology and detection delay
  e14_swim_detect.png       SWIM detection / full-dissemination time vs message loss, per N
  e14_swim_fp.png           false SUSPECT and false DEAD per member-hour vs loss, per suspicion timeout
  e14_swim_summary.csv
  e14_crash.png / .csv      torus N = 16, 3 nodes crash at step 15: accuracy per detection delay, stale vs timeout

    python analysis/e14.py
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

TOPOS = ["ring", "torus", "regular", "exponential", "complete"]
COLORS = dict(zip(TOPOS, ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#7f7f7f"], strict=True))
TARGET_FRAC = 0.9  # "converged": mean model within 90% of the best final accuracy at that N


def runs(prefix: str):
    for d in sorted(RUNS.glob(f"*_{prefix}*")):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if str(cfg.get("name", "")).startswith(prefix):
            yield d, cfg, json.loads((d / "meta.json").read_text())


def load_gossip(prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per run, all metric rows) for gossip emulation runs."""
    per_run, curves = [], []
    for d, cfg, meta in runs(prefix):
        g = cfg["gossip"]
        ch = g.get("churn") or {}
        key = {"name": cfg["name"], "topology": g["topology"], "N": int(cfg["clients"]["n"]), "mode": g["mode"],
               "seed": int(cfg["seed"]), "leave_rate": float(ch.get("leave_rate", 0)),
               "join_rate": float(ch.get("join_rate", 0)), "detect_steps": int(g.get("detect_steps", 0)),
               "stale_mix": bool(g.get("stale_mix", False))}
        m = pd.read_json(d / "metrics.jsonl", lines=True)
        if m.empty:
            continue
        curves.append(m.assign(**key))
        per_run.append({**key, "gap": meta.get("spectral_gap_initial", np.nan),
                        "final_acc": meta.get("final_test_acc", np.nan),
                        "node_acc": m["node_acc_mean"].dropna().iloc[-1] if "node_acc_mean" in m else np.nan,
                        "msgs_per_node": meta.get("msgs_per_node", np.nan),
                        "MB_per_node": meta.get("bytes_per_node", np.nan) / 1e6,
                        "final_consensus": float(m["consensus"].iloc[-1]), "sim_clock_s": meta.get("sim_clock_s")})
    return pd.DataFrame(per_run), (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame())


def topo_figures(df: pd.DataFrame, cur: pd.DataFrame) -> None:
    sync = cur[cur["mode"] == "sync"]
    ns = sorted(sync["N"].unique())
    if not ns:
        return
    # accuracy vs messages
    fig, axes = plt.subplots(1, len(ns), figsize=(4.5 * len(ns), 3.8), squeeze=False)
    for ax, n in zip(axes[0], ns, strict=True):
        for t in TOPOS:
            g = sync[(sync.N == n) & (sync.topology == t)].dropna(subset=["test_acc"])
            if g.empty:
                continue
            m = g.groupby("step")[["msgs_per_node", "test_acc"]].mean()
            ax.plot(m["msgs_per_node"], m["test_acc"], marker=".", color=COLORS[t], label=t)
        ax.set(xscale="log", title=f"N = {n}", xlabel="messages sent per node (cumulative)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("test accuracy of the mean model")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("E14: accuracy vs communication (sync D-PSGD)")
    fig.tight_layout()
    fig.savefig(FIGS / "e14_acc_vs_msgs.png", dpi=150)
    plt.close(fig)

    # consensus distance
    fig, axes = plt.subplots(1, len(ns), figsize=(4.5 * len(ns), 3.8), squeeze=False)
    for ax, n in zip(axes[0], ns, strict=True):
        for t in TOPOS:
            g = sync[(sync.N == n) & (sync.topology == t)]
            if g.empty:
                continue
            m = g.groupby("step")["consensus"].mean()
            ax.plot(m.index, m.values.clip(min=1e-12), color=COLORS[t], label=t)
        ax.set(yscale="log", title=f"N = {n}", xlabel="step")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(r"consensus distance $\frac{1}{n}\sum_i \|x_i-\bar{x}\|^2$")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "e14_consensus.png", dpi=150)
    plt.close(fig)

    # spectral gap vs convergence
    rows = []
    for (n, t, seed), g in sync.groupby(["N", "topology", "seed"]):
        best = df[(df.N == n) & (df["mode"] == "sync")]["final_acc"].max()
        e = g.dropna(subset=["test_acc"])
        hit = e[e["test_acc"] >= TARGET_FRAC * best]
        rows.append({"N": n, "topology": t, "seed": seed, "gap": float(g["spectral_gap"].iloc[0]),
                     "steps_to_target": float(hit["step"].iloc[0]) if len(hit) else np.nan,
                     "final_acc": float(e["test_acc"].iloc[-1]) if len(e) else np.nan})
    conv = pd.DataFrame(rows).groupby(["N", "topology"]).mean(numeric_only=True).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for t in TOPOS:
        g = conv[conv.topology == t]
        if g.empty:
            continue
        for ax, col in zip(axes, ["steps_to_target", "final_acc"], strict=True):
            ax.scatter(g["gap"], g[col], color=COLORS[t], label=t)
            for _, r in g.iterrows():
                ax.annotate(f"N={int(r.N)}", (r.gap, r[col]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    axes[0].set(xscale="log", xlabel="spectral gap 1 - |lambda_2(W)|",
                ylabel=f"steps to {int(TARGET_FRAC * 100)}% of best final acc")
    axes[1].set(xscale="log", xlabel="spectral gap 1 - |lambda_2(W)|", ylabel="final mean-model accuracy")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "e14_gap_vs_conv.png", dpi=150)
    plt.close(fig)

    summary = df.groupby(["mode", "N", "topology"]).agg(
        gap=("gap", "mean"), final_acc=("final_acc", "mean"), final_acc_std=("final_acc", "std"),
        node_acc=("node_acc", "mean"), msgs_per_node=("msgs_per_node", "mean"), MB_per_node=("MB_per_node", "mean"),
        final_consensus=("final_consensus", "mean"), seeds=("seed", "count")).reset_index()
    summary = summary.merge(conv[["N", "topology", "steps_to_target"]], on=["N", "topology"], how="left")
    summary.to_csv(FIGS / "e14_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


def churn_figures(df: pd.DataFrame) -> None:
    if df.empty:
        return
    df = df.assign(churn=df.apply(lambda r: f"leave {r.leave_rate:g} / join {r.join_rate:g}", axis=1))
    s = df.groupby(["topology", "churn", "detect_steps"]).agg(
        final_acc=("final_acc", "mean"), final_acc_std=("final_acc", "std"), node_acc=("node_acc", "mean"),
        final_consensus=("final_consensus", "mean"), seeds=("seed", "count")).reset_index()
    s.to_csv(FIGS / "e14_churn.csv", index=False)
    print(s.round(4).to_string(index=False))
    levels = sorted(s["churn"].unique(), key=lambda c: float(c.split()[1]))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    width = 0.8 / max(1, len(s.groupby(["topology", "detect_steps"])))
    for k, ((t, d), g) in enumerate(s.groupby(["topology", "detect_steps"])):
        g = g.set_index("churn").reindex(levels)
        x = np.arange(len(levels)) + k * width
        ax.bar(x, g["final_acc"], width, yerr=g["final_acc_std"], color=COLORS.get(t, "k"),
               alpha=1.0 if d == 0 else 0.5, label=f"{t}, detect {d}")
    ax.set_xticks(np.arange(len(levels)) + 0.4 - width / 2, levels, fontsize=8)
    ax.set(ylabel="final mean-model accuracy", title="E14: D-PSGD under churn (N = 64)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIGS / "e14_churn.png", dpi=150)
    plt.close(fig)


def crash_figures(df: pd.DataFrame, cur: pd.DataFrame) -> None:
    """Accuracy of the mean model around the crash, per detection delay; stale (solid) vs timeout (dashed)."""
    if df.empty:
        return
    df = df.assign(mix=np.where(df["stale_mix"], "stale", "timeout"))
    s = df.groupby(["detect_steps", "mix"]).agg(
        final_acc=("final_acc", "mean"), final_acc_std=("final_acc", "std"), node_acc=("node_acc", "mean"),
        final_consensus=("final_consensus", "mean"), seeds=("seed", "count")).reset_index()
    s.to_csv(FIGS / "e14_crash.csv", index=False)
    print(s.round(4).to_string(index=False))
    cur = cur.dropna(subset=["test_acc"])
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    delays = sorted(cur["detect_steps"].unique())
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, max(1, len(delays))))
    for c, d in zip(colors, delays, strict=True):
        for stale, ls in ((True, "-"), (False, "--")):
            g = cur[(cur.detect_steps == d) & (cur.stale_mix == stale)]
            if g.empty:
                continue
            m = g.groupby("step")["test_acc"].mean()
            name = "never" if d >= 1000 else f"{d} steps"
            ax.plot(m.index, m.values, ls=ls, color=c, marker=".", ms=3,
                    label=f"detect {name}, {'stale' if stale else 'timeout'}")
    crash = cur.loc[cur["leaves"] > 0, "step"].min() if "leaves" in cur else None
    if crash == crash and crash is not None:
        ax.axvline(crash, color="grey", ls=":", lw=1)
    ax.set(xlabel="step", ylabel="test accuracy of the mean model", title="E14: 3 of 16 nodes crash (torus)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "e14_crash.png", dpi=150)
    plt.close(fig)


def swim_figures() -> None:
    rows = []
    for d, _cfg, _meta in runs("e14_swim"):
        rows += [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
    if not rows:
        return
    df = pd.DataFrame(rows)
    keys = ["nodes", "loss", "churn_per_min", "suspect_ms"]
    s = df.groupby(keys).agg(
        first_suspect_s=("first_suspect_ms", lambda v: v.mean() / 1000),
        detect_s=("first_dead_ms", lambda v: v.mean() / 1000), all_dead_s=("all_dead_ms", lambda v: v.mean() / 1000),
        dissem_s=("dissem_ms", lambda v: v.mean() / 1000), join_spread_s=("join_spread_ms", lambda v: v.mean() / 1000),
        undetected=("undetected", "sum"), crashes=("crashes_scored", "sum"),
        fp_suspect=("fp_suspect", "mean"), fp_dead=("fp_dead", "mean"),
        fp_dead_per_member_hour=("fp_dead_per_member_hour", "mean"),
        msgs_per_member_s=("msgs_per_member_s", "mean"), seeds=("seed", "count")).reset_index()
    s.to_csv(FIGS / "e14_swim_summary.csv", index=False)
    print(s.round(3).to_string(index=False))

    base = s[s.churn_per_min == s.churn_per_min.min()]
    sus0 = base.suspect_ms.min()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for n, g in base[base.suspect_ms == sus0].groupby("nodes"):
        axes[0].plot(g["loss"], g["detect_s"], marker="o", label=f"N={n}")
        axes[1].plot(g["loss"], g["dissem_s"], marker="o", label=f"N={n}")
    axes[0].set(xlabel="message loss rate", ylabel="crash -> first DEAD (s)",
                title=f"detection time (suspect {sus0 / 1000:g} s)")
    axes[1].set(xlabel="message loss rate", ylabel="first DEAD -> all members know (s)",
                title="dissemination of the confirmation")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "e14_swim_detect.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    nmax = base.nodes.max()
    for sus, g in base[base.nodes == nmax].groupby("suspect_ms"):
        axes[0].plot(g["loss"], g["fp_suspect"], marker="o", label=f"suspect {sus / 1000:g} s")
        axes[1].plot(g["loss"], g["fp_dead_per_member_hour"], marker="o", label=f"suspect {sus / 1000:g} s")
    axes[0].set(xlabel="message loss rate", ylabel="false SUSPECT per run (refuted)", title=f"N = {nmax}")
    axes[1].set(xlabel="message loss rate", ylabel="false DEAD per member-hour", title=f"N = {nmax}")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "e14_swim_fp.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(exist_ok=True)
    found = False
    df, cur = load_gossip("e14_topo")
    if not df.empty:
        found = True
        topo_figures(df, cur)
    cdf, _ = load_gossip("e14_churn")
    if not cdf.empty:
        found = True
        churn_figures(cdf)
    xdf, xcur = load_gossip("e14_crash")
    if not xdf.empty:
        found = True
        crash_figures(xdf, xcur)
    if any(True for _ in runs("e14_swim")):
        found = True
        swim_figures()
    if not found:
        raise SystemExit("no finished E14 runs (e14_topo_*, e14_churn_*, e14_crash_*, e14_swim*)")


if __name__ == "__main__":
    main()
