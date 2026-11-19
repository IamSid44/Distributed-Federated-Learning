"""E5: does training survive the leader dying in every phase?

Per (mode, phase): failover time (failpoint -> a new leader), recovery time (failpoint -> the
next committed round), rounds lost (aborted), checker results, and whether the final model is
bit-identical to the no-fault run with the same seed.

    python analysis/e5.py   ->  figures/e5_failover.png, figures/e5_summary.csv
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, RUNS  # noqa: E402

ORDER = ["before_open", "after_open", "keys", "collecting", "after_deadline", "unmasking", "after_aggregated",
         "after_committed"]


def _events(d: Path) -> list[dict]:
    f = d / "coordinator_events.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


FAILPOINT_RUN = re.compile(r"e5_(plain|secagg)_(.+)_t(\d+)$")


def main() -> None:
    rows = []
    for d in RUNS.glob("*_e5_*"):
        if not (d / "meta.json").exists():
            continue
        name = yaml.safe_load((d / "config.yaml").read_text())["name"].removesuffix("_deploy")
        m_name = FAILPOINT_RUN.match(name)  # e3 runs with E=5, the chaos and integration runs match the glob too
        if not m_name:
            continue
        mode, phase, trial = m_name.group(1), m_name.group(2), m_name.group(3)
        meta = json.loads((d / "meta.json").read_text())
        ev = _events(d)
        fp = next((e for e in ev if e["event"] == "failpoint"), None)
        failover = recovery = None
        if fp:
            nxt = [e["t"] for e in ev if e["event"] == "became_leader" and e["t"] > fp["t"]]
            com = [e["t"] for e in ev if e["event"] == "round_committed" and e["t"] > fp["t"]]
            failover = (min(nxt) - fp["t"]) if nxt else None
            recovery = (min(com) - fp["t"]) if com else None
        m = pd.read_json(d / "metrics.jsonl", lines=True)
        checks = json.loads((d / "checks.json").read_text()) if (d / "checks.json").exists() else {}
        rows.append({"mode": mode, "phase": phase, "trial": int(trial), "run_id": d.name,
                     "final_hash": meta.get("final_model_sha256"), "committed": meta.get("committed"),
                     "aborted": int((m["outcome"] == "abort").sum()), "failover_s": failover,
                     "recovery_s": recovery,
                     "checks_failed": sorted(k for k, v in checks.items() if v[0] == "FAIL")})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no finished E5 runs")
    ref = df[df.phase == "none"].set_index(["mode", "trial"])["final_hash"]
    df["same_model_as_no_fault"] = [ref.get((r.mode, r.trial)) == r.final_hash for r in df.itertuples()]
    FIGS.mkdir(exist_ok=True)
    df.sort_values(["mode", "phase", "trial"]).to_csv(FIGS / "e5_runs.csv", index=False)
    faults = df[df.phase != "none"]
    summary = faults.groupby(["mode", "phase"]).agg(
        trials=("trial", "count"), failover_s=("failover_s", "median"), recovery_s=("recovery_s", "median"),
        aborted=("aborted", "mean"), identical_model=("same_model_as_no_fault", "mean"),
        checker_failures=("checks_failed", lambda s: sum(len(x) for x in s))).reset_index()
    summary["order"] = summary["phase"].map({p: i for i, p in enumerate(ORDER)})
    summary = summary.sort_values(["mode", "order"]).drop(columns="order")
    summary.to_csv(FIGS / "e5_summary.csv", index=False)

    modes = sorted(faults["mode"].unique())
    fig, axes = plt.subplots(1, len(modes), figsize=(6.5 * len(modes), 4), squeeze=False)
    for ax, mode in zip(axes[0], modes, strict=True):
        sub = faults[faults["mode"] == mode]
        phases = [p for p in ORDER if p in set(sub.phase)]
        data = [sub[sub.phase == p]["recovery_s"].dropna().tolist() for p in phases]
        ax.boxplot(data, tick_labels=phases)
        fo = [sub[sub.phase == p]["failover_s"].dropna().median() for p in phases]
        ax.plot(range(1, len(phases) + 1), fo, "o", color="tab:red", label="election (median)")
        ax.set(title=f"{mode}: leader killed in round 1", ylabel="seconds from leader death")
        ax.tick_params(axis="x", rotation=40, labelsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("E5: time to elect a new leader (red) and to commit the next round (boxes)")
    fig.tight_layout()
    fig.savefig(FIGS / "e5_failover.png", dpi=150)
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
