"""E10: can we federate an LLM cheaply? Per-domain perplexity, bytes per round, wall clock.

Also evaluates the adapter from the deployed run (20 rounds through Raft and the blob store),
which the coordinator never loads the language model for, and compares it with the emulated run
of the same config.

    python analysis/e10.py   ->  figures/e10_fedlora.png, figures/e10_summary.csv, figures/e10_demo.md
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, RUNS  # noqa: E402

METHODS = ["local", "naive", "ffa", "flora", "full"]


def grid_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, curves = [], []
    for d in RUNS.glob("*_e10_*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if not cfg["name"].startswith("e10_"):
            continue
        _, method, rank = cfg["name"].split("_")
        meta = json.loads((d / "meta.json").read_text())
        m = pd.read_json(d / "metrics.jsonl", lines=True)
        last = m.iloc[-1]
        row = {"method": method, "r": int(rank[1:]), "seed": cfg["seed"], "run_id": meta["run_id"],
               "MB_per_round": float(last.get("bytes_up", 0) + last.get("bytes_down", 0)) / 1e6,
               "shared_params": meta["shared_params"],
               "wall_s_per_round": float(m["round_wall_s"].dropna().mean()),
               "ppl_before": meta["before"]["ppl_mean"]}
        row.update({k: v for k, v in meta["final"].items()})
        rows.append(row)
        if "ppl_mean" in m:
            curves.append(m.dropna(subset=["ppl_mean"])[["committed_round", "ppl_mean"]]
                          .assign(method=method, r=row["r"], seed=cfg["seed"]))
    return pd.DataFrame(rows), (pd.concat(curves) if curves else pd.DataFrame())


def deployed() -> list[dict]:
    """Evaluate each deployed run's final adapter on the held-out text, on the GPU."""
    out = []
    for d in sorted(RUNS.glob("*_e10dep*_deploy_*")):
        if not (d / "meta.json").exists():
            continue
        import torch

        from dfl.common.serialize import bytes_to_vector
        from dfl.fedlora.data import load_domain
        from dfl.fedlora.lora import LoRATrainer

        cfg = yaml.safe_load((d / "config.yaml").read_text())
        meta = json.loads((d / "meta.json").read_text())
        fl = cfg["fedlora"]
        blob = None
        for b in sorted((Path(cfg["deploy"]["state_dir"]).parent / "blobs").glob("b*")):
            p = b / meta["final_model_blob"][:2] / meta["final_model_blob"]
            if p.exists():
                blob = bytes_to_vector(p.read_bytes())
                break
        if blob is None:
            continue
        device = "cuda" if torch.cuda.is_available() else "cpu"
        trainer = LoRATrainer(fl, device, int(cfg["seed"]))
        domains = fl["domains"][: int(cfg["clients"]["n"])]
        res = {"run_id": meta["run_id"], "committed": meta["committed"], "term": meta.get("term"),
               "adapter_sha256": meta["final_model_sha256"]}
        logs = []
        for dom in domains:
            data = load_domain(fl["model"], dom, int(fl["seq_len"]), int(fl["n_train"]), int(fl["n_test"]))
            base = trainer.evaluate(trainer.init_model(int(cfg["seed"])) * 0, data["test"])["ppl"]
            res[f"ppl_{dom}_before"] = base
            res[f"ppl_{dom}"] = trainer.evaluate(blob, data["test"])["ppl"]
            logs.append(math.log(res[f"ppl_{dom}"]))
        res["ppl_mean"] = math.exp(sum(logs) / len(logs))
        emu = [e for e in RUNS.glob("*_e10dep_*") if "_deploy_" not in e.name and (e / "meta.json").exists()]
        if emu:
            em = json.loads((sorted(emu)[-1] / "meta.json").read_text())
            res["emulation_adapter_sha256"] = em.get("adapter_sha256")
            res["identical_to_emulation"] = em.get("adapter_sha256") == meta["final_model_sha256"]
        out.append(res)
        del trainer
    return out


def main() -> None:
    FIGS.mkdir(exist_ok=True)
    df, cur = grid_runs()
    if len(df):
        cols = ["ppl_mean", "ppl_own_domain", "ppl_other_domains", "ppl_before", "MB_per_round", "wall_s_per_round",
                "shared_params"] + sorted(c for c in df.columns if c.startswith("ppl_") and c not in
                                          ("ppl_mean", "ppl_own_domain", "ppl_other_domains", "ppl_before"))
        cols = [c for c in cols if c in df.columns]
        summary = df.groupby(["method", "r"])[cols].mean().reset_index()
        summary["order"] = summary["method"].map({m: i for i, m in enumerate(METHODS)})
        summary = summary.sort_values(["order", "r"]).drop(columns="order")
        summary.to_csv(FIGS / "e10_summary.csv", index=False)
        print(summary.round(3).to_string(index=False))

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
        ax = axes[0]
        for method in METHODS:
            sub = cur[(cur.method == method) & (cur.r == 8)] if len(cur) else cur
            if len(sub):
                g = sub.groupby("committed_round")["ppl_mean"].mean()
                ax.plot(g.index, g.values, marker="o", label=method)
        ax.set(xlabel="round", ylabel="held-out perplexity (geo. mean over 6 domains)", title="rank 8")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax = axes[1]
        r8 = summary[(summary.r == 8) & (summary.method != "local")]
        ax.scatter(r8.MB_per_round, r8.ppl_mean)
        for _, row in r8.iterrows():
            ax.annotate(row.method, (row.MB_per_round, row.ppl_mean), textcoords="offset points", xytext=(5, 3))
        ax.set(xscale="log", xlabel="MB per round (6 clients, up + down)", ylabel="final perplexity",
               title="communication vs quality")
        ax.grid(alpha=0.3, which="both")
        ax = axes[2]
        for method in ("naive", "ffa"):
            s = summary[summary.method == method].sort_values("r")
            ax.plot(s.r, s.ppl_mean, marker="o", label=method)
        ax.set(xscale="log", xticks=[4, 8, 16], xticklabels=["4", "8", "16"], xlabel="LoRA rank",
               ylabel="final perplexity", title="rank")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.suptitle("E10: federated fine-tuning of Qwen2.5-0.5B-Instruct, 6 clients, one text domain each, "
                     "20 rounds")
        fig.tight_layout()
        fig.savefig(FIGS / "e10_fedlora.png", dpi=150)

        demo_runs = df[(df.method == "ffa") & (df.r == 8)].sort_values("seed")
        if len(demo_runs):
            d = next(RUNS.glob(f"{demo_runs.iloc[0].run_id}"))
            demo = json.loads((d / "demo.json").read_text())
            lines = ["# E10 demo: greedy completions before and after federated FFA-LoRA (rank 8)\n"]
            for dom, x in demo.items():
                lines += [f"## {dom}\n", f"**Prompt:** `{x['prompt']!r}`\n",
                          "**Before:**\n", "```\n" + x["before"].strip() + "\n```\n",
                          "**After:**\n", "```\n" + x["after"].strip() + "\n```\n"]
            (FIGS / "e10_demo.md").write_text("\n".join(lines), encoding="utf-8")

    dep = deployed()
    if dep:
        pd.DataFrame(dep).to_csv(FIGS / "e10_deployment.csv", index=False)
        print(pd.DataFrame(dep).T.to_string())


if __name__ == "__main__":
    main()
