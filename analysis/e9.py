"""E9: what does privacy cost in accuracy, and what does it buy?

    python analysis/e9.py [--tag cifar]  ->  figures/e9_accuracy_vs_epsilon.png, figures/e9_summary.csv,
                                figures/e9_inversion.png, figures/e9_inversion.csv,
                                figures/e9_shadow.csv
(the gradient-inversion figure is only made for the default, MNIST, tag; e9_shadow.csv summarizes the
latest `python -m dfl.privacy.shadow --prefix <tag_>e9` run: shadow-model MIA AUC per cohort / mode / sigma)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, RUNS, grid_runs, out_name, parse_args, prefix  # noqa: E402

COHORTS = ["c20", "c100", "c500"]  # plotted in this order when present


def load_runs(pfx: str) -> tuple[pd.DataFrame, dict | None]:
    rows, cfg0 = [], None
    for r in grid_runs(pfx):
        cohort, mode, sigma = r.parts
        cfg0 = cfg0 or r.cfg
        meta, m = r.meta, r.metrics()
        rows.append({"cohort": cohort, "mode": mode, "sigma": float(sigma[1:]), "seed": r.seed,
                     "acc": meta["final_test_acc"], "epsilon": meta.get("epsilon", np.inf),
                     "mia_sample": meta.get("mia_auc_sample"), "mia_client": meta.get("mia_auc_client"),
                     "clipped_frac": m["clipped_frac"].mean() if "clipped_frac" in m else np.nan,
                     "saturated": int(m["saturated"].sum()) if "saturated" in m else 0,
                     "diverged": meta.get("diverged", False), "run_id": meta["run_id"]})
    return pd.DataFrame(rows), cfg0


def accuracy_vs_epsilon(df: pd.DataFrame, cfg0: dict, tag: str) -> None:
    summary = df.groupby(["cohort", "mode", "sigma"]).agg(
        epsilon=("epsilon", "mean"), acc=("acc", "mean"), acc_std=("acc", "std"), acc_min=("acc", "min"),
        mia_sample=("mia_sample", "mean"), mia_client=("mia_client", "mean"),
        clipped_frac=("clipped_frac", "mean"), saturated=("saturated", "sum"), seeds=("seed", "count")
    ).reset_index()
    cohorts = [c for c in COHORTS if c in set(df.cohort)] + sorted(set(df.cohort) - set(COHORTS))
    summary["order"] = summary["cohort"].map({c: i for i, c in enumerate(cohorts)})
    summary = summary.sort_values(["order", "mode", "sigma"]).drop(columns="order")
    summary.to_csv(out_name("e9", "summary", tag, "csv"), index=False)
    print(summary.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, len(cohorts), figsize=(5 * len(cohorts), 4.2), sharey=True, squeeze=False)
    n_total = int(cfg0["clients"]["n"])
    for ax, cohort in zip(axes[0], cohorts, strict=True):
        sub = summary[summary.cohort == cohort]
        for mode, style in (("central", "o-"), ("distributed", "s--")):
            s = sub[sub["mode"] == mode].sort_values("epsilon")
            ax.errorbar(s.epsilon, s.acc, yerr=s.acc_std.fillna(0), fmt=style, capsize=3, label=f"{mode} DP")
            for e, a, sg in zip(s.epsilon, s.acc, s.sigma, strict=True):
                if mode == "central":
                    ax.annotate(f"σ={sg:g}", (e, a), textcoords="offset points", xytext=(4, -10), fontsize=7)
        for mode, color in (("nodp", "black"), ("cliponly", "grey")):
            ref = sub[sub["mode"] == mode]
            if len(ref):
                ax.axhline(float(ref.acc.iloc[0]), color=color, ls=":", lw=1,
                           label="no DP" if mode == "nodp" else "clipping only")
        n = cohort[1:]
        ax.set(xscale="log", title=f"{n} clients per round (q = {int(n) / n_total:g})", xlabel="ε at δ = 1e-5")
        ax.grid(alpha=0.3, which="both")
    axes[0][0].set_ylabel("final test accuracy (mean ± std, 3 seeds)")
    axes[0][0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"E9: accuracy vs privacy, client-level DP-FedAvg on {cfg0['dataset']['name']}, "
                 f"N = {n_total}, {cfg0['rounds']} rounds")
    fig.tight_layout()
    fig.savefig(out_name("e9", "accuracy_vs_epsilon", tag), dpi=150)


def inversion() -> None:
    runs = sorted(d for d in RUNS.glob("*_e9inv_*") if (d / "meta.json").exists())
    if not runs:
        print("no inversion run")
        return
    d = runs[-1]
    res = pd.DataFrame(json.loads((d / "results.json").read_text()))
    res["kind"] = res["scenario"].str.rsplit("_", n=1).str[0]
    table = res.groupby("kind", sort=False).agg(psnr=("psnr", "mean"), ssim=("ssim", "mean"),
                                                images=("psnr", "count"), noise=("noise", "first")).reset_index()
    table.to_csv(FIGS / "e9_inversion.csv", index=False)
    print(table.round(3).to_string(index=False))

    imgs = np.load(d / "images.npz")
    rows = [("plain_b1_0", "plain update, B=1"), ("plain_b4_0", "plain update, B=4"),
            ("noise_1e-03_0", "clipped + noise m=1e-3"), ("noise_3e-01_0", "distributed DP share (σ=1, K=14)"),
            ("secagg20_0", "SecAgg sum of 20")]
    fig, axes = plt.subplots(len(rows), 9, figsize=(11, 1.45 * len(rows)))
    for ax in axes.flat:
        ax.axis("off")
    for i, (key, title) in enumerate(rows):
        if f"{key}_truth" not in imgs:
            continue
        t, r = imgs[f"{key}_truth"], imgs[f"{key}_recon"]
        n = min(4, len(t))
        for j in range(n):
            axes[i, j].imshow(t[j], cmap="gray", vmin=0, vmax=1)
            axes[i, 5 + j].imshow(r[j], cmap="gray", vmin=0, vmax=1)
        sub = res[res.scenario == key]
        axes[i, 4].text(0.5, 0.5, f"{title}\nPSNR {sub.psnr.mean():.1f} dB\nSSIM {sub.ssim.mean():.2f}",
                        ha="center", va="center", fontsize=7, transform=axes[i, 4].transAxes)
    axes[0, 1].set_title("original", fontsize=8)
    axes[0, 6].set_title("reconstructed by the server", fontsize=8)
    fig.suptitle("E9: gradient inversion of one FedSGD update (McMahan CNN, Inverting Gradients attack)")
    fig.tight_layout()
    fig.savefig(FIGS / "e9_inversion.png", dpi=150)


def shadow(pfx: str, tag: str) -> None:
    """Shadow-model MIA AUC (dfl.privacy.shadow) next to the loss-threshold AUC, per grid point."""
    # run dirs are <stamp>_<name>_<hash8>; match the name exactly so "e9shadow" does not also pick "cifar_e9shadow"
    pat = re.compile(rf"^\d{{8}}-\d{{6}}_{re.escape(pfx)}shadow_[0-9a-f]{{8}}$")
    runs = sorted(d for d in RUNS.iterdir() if pat.match(d.name) and (d / "results.json").exists())
    if not runs:
        print(f"no {pfx}shadow run (python -m dfl.privacy.shadow --prefix {pfx})")
        return
    rows = json.loads((runs[-1] / "results.json").read_text())
    df = pd.DataFrame(rows)
    if df.empty:
        return
    parts = df["name"].str.removeprefix(pfx + "_").str.split("_")
    df = df.assign(cohort=parts.str[0], mode=parts.str[1], sigma=parts.str[2].str[1:].astype(float))
    s = df.groupby(["cohort", "mode", "sigma"]).agg(
        shadow_auc=("shadow_auc", "mean"), shadow_auc_std=("shadow_auc", "std"), epsilon=("epsilon", "mean"),
        acc=("final_test_acc", "mean"), seeds=("seed", "count")).reset_index()
    s.to_csv(out_name("e9", "shadow", tag, "csv"), index=False)
    print(s.round(4).to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    tag = parse_args(__doc__, argv).tag
    FIGS.mkdir(exist_ok=True)
    df, cfg0 = load_runs(prefix("e9", tag))
    if len(df):
        accuracy_vs_epsilon(df, cfg0, tag)
    else:
        print("no finished E9 grid runs")
    shadow(prefix("e9", tag), tag)
    if not tag:
        inversion()


if __name__ == "__main__":
    main()
