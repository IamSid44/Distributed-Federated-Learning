"""E10: federated LoRA fine-tuning of a small LLM. Three views, one per subcommand:

    python analysis/e10.py [sweep] [--prefix e10s]   Dolly-15k emulation sweep (dfl.fedlora.run;
        e10s: 0.5B sweep, e10h: 1.5B headline). Held-out perplexity per domain (Dolly category) vs
        round per aggregation rule, communication per round, aggregation error of naive A/B averaging
        -> figures/<prefix>_ppl.png, <prefix>_domains.png, <prefix>_comm.png, <prefix>_summary.csv
    python analysis/e10.py flat [--prefix e10flat]   the flat-adapter grid on 6 text domains
        (dfl.fedlora.run_flat, experiments/e10/flat_grid.yaml): perplexity, bytes, rank
        -> figures/<prefix>_fedlora.png, <prefix>_summary.csv, <prefix>_demo.md
    python analysis/e10.py deployed [--name e10dep] [--no-eval]   each deployed run's final adapter
        (fetched from its blob store; the coordinator never loads the LLM) compared bit for bit with
        the emulated twin (dfl.fedlora.run_flat on the same config) and evaluated per text domain
        -> figures/<name>_deployment.csv   (the evaluation loads the base model: run on a GPU node)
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
        if "best_round" in meta:  # early stopping on the validation split: test numbers at that round
            row.update(best_round=meta["best_round"], ppl_mean_es=meta["best_ppl_mean"],
                       ppl_worst_es=meta["best_ppl_worst"], ppl_base=float(m.ppl_mean.dropna().iloc[0]))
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


def sweep(prefix: str) -> None:
    cur, summ = load(prefix)
    FIGS.mkdir(exist_ok=True)
    table = summ.groupby(["split", "method"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    table["n_seeds"] = summ.groupby(["split", "method"]).size().to_numpy()
    table.to_csv(FIGS / f"{prefix}_summary.csv", index=False)
    cols = ["split", "method", "n_seeds", "ppl_mean", "ppl_worst", "MB_up_per_round", "MB_down_per_round",
            "GB_total", "wall_h"] + [c for c in ("ppl_base", "best_round", "ppl_mean_es", "ppl_worst_es",
                                                 "agg_error_mean", "rougeL") if c in table]
    print(table[cols].round(4).to_string(index=False))
    plot_ppl(cur, prefix)
    plot_domains(summ, prefix)
    plot_comm(cur, summ, prefix)
    print(f"figures -> {FIGS}/{prefix}_*.png")


# ------------------------------------------------------------------ flat-adapter grid (run_flat)
FLAT_METHODS = ["local", "naive", "ffa", "flora", "full"]


def flat_runs(prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, curves = [], []
    for d in sorted(RUNS.glob(f"*_{prefix}_*")):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        parts = cfg["name"].split("_")
        if len(parts) != 3 or parts[0] != prefix:  # <prefix>_<method>_r<rank>
            continue
        _, method, rank = parts
        meta = json.loads((d / "meta.json").read_text())
        m = pd.read_json(d / "metrics.jsonl", lines=True)
        last = m.iloc[-1]
        row = {"method": method, "r": int(rank[1:]), "seed": cfg["seed"], "run_id": meta["run_id"],
               "MB_per_round": float(last.get("bytes_up", 0) + last.get("bytes_down", 0)) / 1e6,
               "shared_params": meta["shared_params"],
               "wall_s_per_round": float(m["round_wall_s"].dropna().mean()),
               "ppl_before": meta["before"]["ppl_mean"]}
        row.update(meta["final"])
        rows.append(row)
        if "ppl_mean" in m:
            curves.append(m.dropna(subset=["ppl_mean"])[["committed_round", "ppl_mean"]]
                          .assign(method=method, r=row["r"], seed=cfg["seed"]))
    return pd.DataFrame(rows), (pd.concat(curves) if curves else pd.DataFrame())


def flat(prefix: str) -> None:
    df, cur = flat_runs(prefix)
    if not len(df):
        raise SystemExit(f"no finished {prefix} runs under {RUNS}")
    FIGS.mkdir(exist_ok=True)
    head = ["ppl_mean", "ppl_own_domain", "ppl_other_domains", "ppl_before"]
    cols = [*head, "MB_per_round", "wall_s_per_round", "shared_params"]
    cols += sorted(c for c in df.columns if c.startswith("ppl_") and c not in head)
    cols = [c for c in cols if c in df.columns]
    summary = df.groupby(["method", "r"])[cols].mean().reset_index()
    summary["order"] = summary["method"].map({m: i for i, m in enumerate(FLAT_METHODS)})
    summary = summary.sort_values(["order", "r"]).drop(columns="order")
    summary.to_csv(FIGS / f"{prefix}_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    ax = axes[0]
    for method in FLAT_METHODS:
        sub = cur[(cur.method == method) & (cur.r == 8)] if len(cur) else cur
        if len(sub):
            g = sub.groupby("committed_round")["ppl_mean"].mean()
            ax.plot(g.index, g.values, marker="o", label=method, color=COLOR.get(method, "#555555"))
    ax.set(xlabel="round", ylabel="held-out perplexity (geo. mean over domains)", title="rank 8")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax = axes[1]
    r8 = summary[(summary.r == 8) & (summary.method != "local")]
    ax.scatter(r8.MB_per_round, r8.ppl_mean)
    for _, row in r8.iterrows():
        ax.annotate(row.method, (row.MB_per_round, row.ppl_mean), textcoords="offset points", xytext=(5, 3))
    ax.set(xscale="log", xlabel="MB per round (all clients, up + down)", ylabel="final perplexity",
           title="communication vs quality")
    ax.grid(alpha=0.3, which="both")
    ax = axes[2]
    for method in ("naive", "ffa"):
        s = summary[summary.method == method].sort_values("r")
        ax.plot(s.r, s.ppl_mean, marker="o", label=method, color=COLOR[method])
    ax.set(xscale="log", xticks=[4, 8, 16], xticklabels=["4", "8", "16"], xlabel="LoRA rank",
           ylabel="final perplexity", title="rank")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.suptitle(f"E10 ({prefix}): flat-adapter federated fine-tuning, one text domain per client")
    fig.tight_layout()
    fig.savefig(FIGS / f"{prefix}_fedlora.png", dpi=150)
    plt.close(fig)

    demo_runs = df[(df.method == "ffa") & (df.r == 8)].sort_values("seed")
    demo_file = RUNS / str(demo_runs.iloc[0].run_id) / "demo.json" if len(demo_runs) else None
    demo = json.loads(demo_file.read_text()) if demo_file is not None and demo_file.exists() else {}
    if demo:
        lines = ["# E10 demo: greedy completions before and after federated FFA-LoRA (rank 8)\n"]
        for dom, x in demo.items():
            lines += [f"## {dom}\n", f"**Prompt:** `{x['prompt']!r}`\n",
                      "**Before:**\n", "```\n" + x["before"].strip() + "\n```\n",
                      "**After:**\n", "```\n" + x["after"].strip() + "\n```\n"]
        (FIGS / f"{prefix}_demo.md").write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ deployed runs
def _final_blob(run_dir: Path, cfg: dict, blob_hash: str):
    """The final adapter from the run's blob store: runs/<id>/blobs/b*/<h[:2]>/<h> (merged layout),
    or the older layout next to deploy.state_dir."""
    from dfl.common.serialize import bytes_to_vector

    for root in (run_dir / "blobs", Path(cfg["deploy"]["state_dir"]).parent / "blobs"):
        for b in sorted(root.glob("b*")):
            p = b / blob_hash[:2] / blob_hash
            if p.exists():
                return bytes_to_vector(p.read_bytes())
    return None


def emulated_twins(name: str) -> dict[int, dict]:
    """seed -> meta of the newest finished run_flat run named `name` (the emulated twin)."""
    out: dict[int, dict] = {}
    for d in sorted(RUNS.glob(f"*_{name}_*")):
        if "_deploy_" in d.name or not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        meta = json.loads((d / "meta.json").read_text())
        if cfg.get("name") == name and "adapter_sha256" in meta:
            out[int(cfg["seed"])] = meta
    return out


def deployed(name: str = "e10dep", evaluate: bool = True) -> list[dict]:
    """Each deployed run of config `name`: bit-identity with its emulated twin and, with `evaluate`,
    the final adapter's held-out perplexity per text domain (loads the base model)."""
    twins = emulated_twins(name)
    out = []
    for d in sorted(RUNS.glob(f"*_{name}_deploy_*")):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if cfg.get("name") != f"{name}_deploy":
            continue
        meta = json.loads((d / "meta.json").read_text())
        seed = int(cfg["seed"])
        twin = twins.get(seed)
        res = {"run_id": d.name,  # a merged deployment's meta says "run"
               "seed": seed, "committed": meta.get("committed"), "term": meta.get("term"),
               "adapter_sha256": meta.get("final_model_sha256"),
               "emulation_adapter_sha256": twin["adapter_sha256"] if twin else None}
        res["identical_to_emulation"] = twin is not None and twin["adapter_sha256"] == res["adapter_sha256"]
        if evaluate and meta.get("final_model_blob"):
            res.update(evaluate_adapter(d, cfg, meta["final_model_blob"]))
        out.append(res)
    return out


def evaluate_adapter(run_dir: Path, cfg: dict, blob_hash: str) -> dict:
    """Held-out perplexity per text domain of the base model and of base + the final adapter."""
    import math

    import torch

    from dfl.fedlora.lora import LoRATrainer
    from dfl.fedlora.textdomains import load_domain
    from dfl.workloads import fedlora_settings

    blob = _final_blob(run_dir, cfg, blob_hash)
    if blob is None:
        return {"note": "final adapter blob not found"}
    fl = fedlora_settings(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = LoRATrainer(fl, device, int(cfg["seed"]))
    zero = trainer.init_model(int(cfg["seed"])) * 0  # B = 0: the base model
    res, logs = {}, []
    for dom in fl["domains"][: int(cfg["clients"]["n"])]:
        data = load_domain(fl["model"], dom, int(fl["seq_len"]), int(fl["n_train"]), int(fl["n_test"]))
        res[f"ppl_{dom}_before"] = trainer.evaluate(zero, data["test"])["ppl"]
        res[f"ppl_{dom}"] = trainer.evaluate(blob, data["test"])["ppl"]
        logs.append(math.log(res[f"ppl_{dom}"]))
    res["ppl_mean"] = math.exp(sum(logs) / len(logs))
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="sweep", choices=["sweep", "flat", "deployed"])
    ap.add_argument("--prefix", help="sweep: e10s (default) | e10h; flat: e10flat (default)")
    ap.add_argument("--name", default="e10dep", help="deployed: the config name (its runs are <name>_deploy)")
    ap.add_argument("--no-eval", action="store_true", help="deployed: only the bit-identity check")
    a = ap.parse_args(argv)
    if a.cmd == "sweep":
        sweep(a.prefix or "e10s")
        return
    if a.cmd == "flat":
        flat(a.prefix or "e10flat")
        return
    dep = deployed(a.name, evaluate=not a.no_eval)
    if not dep:
        raise SystemExit(f"no finished {a.name}_deploy runs under {RUNS}")
    FIGS.mkdir(exist_ok=True)
    pd.DataFrame(dep).to_csv(FIGS / f"{a.name}_deployment.csv", index=False)
    print(pd.DataFrame(dep).T.to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
