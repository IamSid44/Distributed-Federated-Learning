"""E13: update compression. Accuracy vs communication, per compressor.

Reads finished runs e13_compress_* (FL, python -m dfl.grid experiments/e13/compress.yaml) and
e13_cgossip_* (CHOCO-gossip, python -m dfl.gossip.run --config experiments/e13/compress_gossip.yaml).
`--tag mnist` reads the MNIST variant instead (mnist_e13_*, experiments/e13/mnist_grid.yaml: the McMahan CNN,
N = 10, K = 5, 30 rounds; the deploy-mode branch's 8-method table) and prefixes the outputs with mnist_.

  e13_compression.png             FL test accuracy vs cumulative uplink MB (log x); left with error feedback,
                                  right without; the uncompressed run is in both
  e13_ratio.png                   FL final accuracy vs compression ratio (dense / compressed uplink bytes)
  e13_summary.csv                 per compressor: ratio, final / best accuracy, uplink MB (total and per
                                  round), uplink MB to a target accuracy
  e13_cgossip_acc_vs_bytes.png    gossip mean-model accuracy vs cumulative MB sent per node
  e13_cgossip_summary.csv         per compressor (and gamma): final accuracy, MB per node, consensus

Target accuracy: TARGET_FRAC (95%) of the uncompressed run's final accuracy. Cumulative uplink bytes are
exact counts of the wire format in dfl/plugins/compress.py (values + indices / norms / sign bits);
the downlink is dense in every run and not counted.

    python analysis/e13.py [--tag mnist]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, grid_runs, parse_args  # noqa: E402

TARGET_FRAC = 0.95
KIND_COLOR = {"none": "#000000", "topk": "#d62728", "randk": "#ff7f0e", "qsgd": "#1f77b4", "q8": "#9467bd",
              "sign": "#2ca02c"}
KIND_ORDER = ["none", "topk", "randk", "qsgd", "q8", "sign"]
OUT = ""  # output-name prefix: "" or "mnist_" (--tag mnist)


def label(cfg: dict) -> str:
    """'topk 1%', 'qsgd 4 bit', ... from the run's compress block."""
    c = cfg.get("compress") or {}
    kind = c.get("kind", "none")
    if kind in ("topk", "randk"):
        return f"{kind} {float(c['k_frac']) * 100:g}%"
    if kind == "qsgd":
        return f"qsgd {int(c['bits'])} bit"
    if kind == "q8":
        return "8 bit"
    return kind


def ef_of(cfg: dict) -> bool:
    c = cfg.get("compress") or {}
    return c.get("kind", "none") != "none" and bool(c.get("error_feedback", True))


def gamma_of(cfg: dict) -> float:
    return float((cfg.get("gossip") or {}).get("compress_gamma", 1.0))


def load_fl(pfx: str = "e13_compress") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per run, per-round curves with cumulative uplink bytes)."""
    per_run, curves = [], []
    for r in grid_runs(pfx):
        m = r.metrics()
        up = m["cum_bytes_up_compressed"] if "cum_bytes_up_compressed" in m else m["bytes_up"].cumsum()
        m = m.assign(cum_up_MB=up / 1e6)
        ev = m.dropna(subset=["test_acc"])
        if ev.empty:
            continue
        kind = r.cfg["compress"]["kind"]
        key = {"comp": "-".join(r.parts), "kind": kind, "label": label(r.cfg), "ef": ef_of(r.cfg), "seed": r.seed}
        sent = float(up.iloc[-1])  # bytes
        curves.append(ev[["committed_round", "test_acc", "cum_up_MB"]].assign(**key))
        per_run.append({**key, "final_acc": r.meta.get("final_test_acc", float(ev["test_acc"].iloc[-1])),
                        "best_acc": float(ev["test_acc"].max()), "uplink_MB": sent / 1e6,
                        "uplink_MB_per_round": sent / 1e6 / max(1, len(m)),
                        "ratio": float(m["bytes_up"].sum() / max(sent, 1.0)),
                        "diverged": bool(r.meta.get("diverged", False)), "rounds": int(ev["committed_round"].max())})
    return pd.DataFrame(per_run), (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame())


def _order(df: pd.DataFrame) -> list[str]:
    """Compressor names: by kind, then by decreasing compression ratio (increasing size)."""
    d = df.groupby(["comp", "kind"])["ratio"].mean().reset_index()
    d["k"] = d["kind"].map(KIND_ORDER.index)
    return list(d.sort_values(["k", "ratio"]).comp)


def fl_figures(df: pd.DataFrame, cur: pd.DataFrame) -> None:
    base = df[df.comp == "none"]
    target = TARGET_FRAC * float(base["final_acc"].mean()) if len(base) else np.nan

    rows = []
    for comp in _order(df):
        g = df[df.comp == comp]
        reach = []
        for _, c in cur[cur.comp == comp].groupby("seed"):
            hit = c[c["test_acc"] >= target].sort_values("committed_round")
            reach.append(float(hit["cum_up_MB"].iloc[0]) if len(hit) else np.nan)
        rows.append({"comp": comp, "label": g["label"].iloc[0], "kind": g["kind"].iloc[0], "ef": bool(g["ef"].iloc[0]),
                     "ratio": g["ratio"].mean(), "final_acc": g["final_acc"].mean(),
                     "final_acc_std": g["final_acc"].std(),
                     "best_acc": g["best_acc"].mean(), "uplink_MB": g["uplink_MB"].mean(),
                     "uplink_MB_per_round": g["uplink_MB_per_round"].mean(),
                     "MB_to_target": float(np.nanmean(reach)) if not np.all(np.isnan(reach)) else np.nan,
                     "reached": int(np.sum(~np.isnan(reach))), "diverged": int(g["diverged"].sum()), "seeds": len(g)})
    s = pd.DataFrame(rows)
    s["target"] = target
    s.to_csv(FIGS / f"{OUT}e13_summary.csv", index=False)
    print(f"target accuracy {target:.4f} ({TARGET_FRAC:.0%} of the uncompressed final accuracy)")
    print(s.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, ef, title in zip(axes, [True, False], ["with error feedback", "without error feedback"], strict=True):
        for comp in _order(df):
            g = cur[cur.comp == comp]
            if g["kind"].iloc[0] != "none" and bool(g["ef"].iloc[0]) != ef:
                continue
            m = g.groupby("committed_round")[["cum_up_MB", "test_acc"]].mean()
            kind = g["kind"].iloc[0]
            ax.plot(m["cum_up_MB"], m["test_acc"], color=KIND_COLOR[kind], lw=2 if kind == "none" else 1.3,
                    alpha=1.0, label=g["label"].iloc[0],
                    ls=["-", "--", ":", "-."][len([c for c in ax.lines if c.get_color() == KIND_COLOR[kind]]) % 4])
        if target == target:
            ax.axhline(target, color="grey", ls=":", lw=1)
        ax.set(xscale="log", title=title, xlabel="cumulative uplink traffic, all clients (MB)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    axes[0].set_ylabel(f"test accuracy ({'MNIST' if OUT else 'CIFAR-10'}, Dirichlet 0.5)")
    fig.suptitle("E13: accuracy vs uplink bytes under update compression")
    fig.tight_layout()
    fig.savefig(FIGS / f"{OUT}e13_compression.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for _, r in s.iterrows():
        ax.errorbar(r["ratio"], r["final_acc"], yerr=0 if pd.isna(r["final_acc_std"]) else r["final_acc_std"],
                    marker="o" if r["ef"] or r["kind"] == "none" else "x", color=KIND_COLOR[r["kind"]], capsize=2)
        ax.annotate(r["comp"].replace("-noef", "").replace("-ef", " EF" if r["kind"] != "none" else ""),
                    (r["ratio"], r["final_acc"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set(xscale="log", xlabel="compression ratio (dense / compressed uplink bytes)", ylabel="final test accuracy",
           title="E13: final accuracy vs compression (o: EF or none, x: no EF)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / f"{OUT}e13_ratio.png", dpi=150)
    plt.close(fig)


def load_gossip() -> tuple[pd.DataFrame, pd.DataFrame]:
    per_run, curves = [], []
    for r in grid_runs("e13_cgossip"):
        m = r.metrics()
        ev = m.dropna(subset=["test_acc"])
        if ev.empty:
            continue
        key = {"comp": "-".join(r.parts), "kind": r.cfg["compress"]["kind"], "label": label(r.cfg),
               "gamma": gamma_of(r.cfg), "seed": r.seed}
        curves.append(ev[["step", "test_acc", "consensus"]].assign(**key, MB=ev["bytes_per_node"] / 1e6))
        per_run.append({**key, "final_acc": r.meta.get("final_test_acc", np.nan),
                        "MB_per_node": r.meta.get("bytes_per_node", np.nan) / 1e6,
                        "final_consensus": float(m["consensus"].iloc[-1]),
                        "diverged": bool(r.meta.get("diverged", False))})
    return pd.DataFrame(per_run), (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame())


def gossip_figures(df: pd.DataFrame, cur: pd.DataFrame) -> None:
    base = df[df.comp == "none"]["MB_per_node"].mean()
    s = df.groupby(["comp", "kind", "label", "gamma"]).agg(
        final_acc=("final_acc", "mean"), final_acc_std=("final_acc", "std"), MB_per_node=("MB_per_node", "mean"),
        final_consensus=("final_consensus", "mean"), diverged=("diverged", "sum"),
        seeds=("seed", "count")).reset_index()
    s["ratio"] = base / s["MB_per_node"]
    s["k"] = s["kind"].map(KIND_ORDER.index)
    s = s.sort_values(["k", "ratio"]).drop(columns="k")
    s.to_csv(FIGS / "e13_cgossip_summary.csv", index=False)
    print(s.round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for comp, g in cur.groupby("comp"):
        if "-g" in comp:  # gamma sweep extras go in the table only
            continue
        m = g.groupby("step")[["MB", "test_acc"]].mean()
        kind = g["kind"].iloc[0]
        ax.plot(m["MB"].clip(lower=1e-6), m["test_acc"], color=KIND_COLOR[kind], marker=".", ms=3,
                lw=2 if kind == "none" else 1.2, label=g["label"].iloc[0])
    ax.set(xscale="log", xlabel="cumulative MB sent per node", ylabel="test accuracy of the mean model",
           title="E13: CHOCO-gossip, accuracy vs bytes (torus, N = 16)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "e13_cgossip_acc_vs_bytes.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    global OUT
    a = parse_args(__doc__, argv)
    FIGS.mkdir(exist_ok=True)
    if a.tag:
        OUT = f"{a.tag}_"
        df, cur = load_fl(f"{a.tag}_e13")
        if df.empty:
            raise SystemExit(f"no finished E13 runs ({a.tag}_e13_*)")
        fl_figures(df, cur)
        return
    found = False
    df, cur = load_fl()
    if not df.empty:
        found = True
        fl_figures(df, cur)
    gdf, gcur = load_gossip()
    if not gdf.empty:
        found = True
        gossip_figures(gdf, gcur)
    if not found:
        raise SystemExit("no finished E13 compression runs (e13_compress_*, e13_cgossip_*)")


if __name__ == "__main__":
    main()
