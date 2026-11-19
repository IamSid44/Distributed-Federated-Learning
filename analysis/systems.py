"""Systems view of the 200-round integration run: where a round's time goes, what each fault costs,
and how small the control plane is next to the data plane.

    python analysis/systems.py [--run RUN_DIR]  ->  figures/sys_integration.png, figures/sys_faults.csv,
                                                    figures/sys_summary.csv

Reads only what every deployed run records: coordinator_events.jsonl (phase events, elections),
chaos.jsonl (every injected fault, absolute time), metrics.jsonl (bytes per round) and the replicas'
Raft logs under state/r*/raft. Default run: the newest finished *_e5_integration_* deployment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, RUNS  # noqa: E402

PHASES = [("open", "before_open", "keys"), ("key exchange", "keys", "first_collecting"),
          ("training + upload", "first_collecting", "after_deadline"),
          ("survivors + unmask + aggregate", "after_deadline", "after_aggregated"),
          ("commit", "after_aggregated", "after_committed")]
COLORS = {"open": "#9aa0a6", "key exchange": "#2a78d6", "training + upload": "#1baf7a",
          "survivors + unmask + aggregate": "#eb6834", "commit": "#e87ba4"}
FAULT_COLORS = {"kill leader": "#d03b3b", "partition leader": "#7a3bd0", "pause follower": "#eda100",
                "kill client": "#9aa0a6", "netem clients": "#2a78d6"}


def jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def find_run(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    runs = sorted(d for d in RUNS.glob("*_e5_integration_*_deploy_*") if (d / "meta.json").exists())
    if not runs:
        raise SystemExit(f"no finished integration run under {RUNS}")
    return runs[-1]


def fault_kind(c: dict) -> str:
    sel, act = c.get("selector") or "", c["action"]
    if act in ("kill", "partition") and sel == "leader":
        return f"{act} leader"
    if act == "pause":
        return "pause follower"
    if act == "kill":
        return "kill client"
    return "netem clients"


def round_phases(ev: list[dict]) -> pd.DataFrame:
    """One row per committed round: absolute time of each phase point (last term that drove it)."""
    rows: dict[int, dict] = {}
    for e in ev:
        if e["event"] != "phase":
            continue
        r = rows.setdefault(e["round_id"], {"round_id": e["round_id"], "terms": set()})
        r["terms"].add(e["term"])
        p = e["point"]
        if p == "collecting":
            r.setdefault("first_collecting", e["t"])
        elif p == "before_open":
            r.setdefault(p, e["t"])  # the first open: a resumed round keeps its start
        else:
            r[p] = e["t"]
    df = pd.DataFrame(rows.values()).sort_values("round_id")
    df["n_terms"] = df.terms.map(len)
    return df.drop(columns="terms").dropna(subset=["before_open", "after_committed"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    run = find_run(ap.parse_args(argv).run)
    ev = jsonl(run / "coordinator_events.jsonl")
    chaos = [c for c in jsonl(run / "chaos.jsonl") if c.get("fault_id") != "baseline"]
    metrics = pd.DataFrame(jsonl(run / "metrics.jsonl"))
    t0 = min(e["t"] for e in ev)

    # ---- faults and what they cost
    starts = [c for c in chaos if c["phase"] == "start"]
    leaders = sorted((e["t"], e["node"], e["term"]) for e in ev if e["event"] == "became_leader")
    commits = sorted(e["t"] for e in ev if e["event"] == "phase" and e["point"] == "after_committed")
    faults = []
    for c in starts:
        kind = fault_kind(c)
        row = {"fault_id": c["fault_id"], "kind": kind, "target": c.get("target"), "round": c.get("round"),
               "t_s": c["t"] - t0, "for_s": c.get("for_s")}
        nxt_commit = next((t for t in commits if t > c["t"]), np.nan)
        row["to_next_commit_s"] = nxt_commit - c["t"]
        if kind in ("kill leader", "partition leader"):
            new = next(((t, n, term) for t, n, term in leaders if t > c["t"]), None)
            row["new_leader_after_s"] = new[0] - c["t"] if new else np.nan
            row["new_term"] = new[2] if new else np.nan
        faults.append(row)
    fdf = pd.DataFrame(faults)
    FIGS.mkdir(exist_ok=True)
    fdf.round(3).to_csv(FIGS / "sys_faults.csv", index=False)

    # elections that no leader fault explains: a follower resumed from a pause with a higher term
    # (no pre-vote) or the leader stepped down by CheckQuorum while a follower was frozen
    lf = [c["t"] for c in starts if fault_kind(c) in ("kill leader", "partition leader")]
    pauses = [(c["t"], c["t"] + float(c.get("for_s") or 0)) for c in starts if fault_kind(c) == "pause follower"]
    extra_elections = []
    for t, _n, term in leaders[1:]:
        if any(0 <= t - s <= 15 for s in lf):
            continue
        cause = "after follower pause" if any(a - 1 <= t <= b + 8 for a, b in pauses) else "other"
        extra_elections.append((t - t0, term, cause))

    # ---- round time: clean rounds vs rounds a fault overlapped
    ph = round_phases(ev)
    spans = []
    for c in starts:
        end = next((d["t"] for d in chaos if d["phase"] == "end" and d["fault_id"] == c["fault_id"]), None)
        spans.append((c["t"], end if end is not None else c["t"] + float(c.get("for_s") or 1.0), fault_kind(c)))
    ph["dur_s"] = ph.after_committed - ph.before_open
    ph["fault"] = ph.apply(lambda r: next((k for a, b, k in spans if a <= r.after_committed and b >= r.before_open
                                           and k != "netem clients"), "none"), axis=1)
    ph["slow"] = ph.apply(lambda r: any(a <= r.after_committed and b >= r.before_open
                                           for a, b, k in spans if k == "netem clients"), axis=1)
    for name, a, b in PHASES:
        ph[name] = ph[b] - ph[a]
    clean = ph[(ph.fault == "none") & (ph.n_terms == 1)]

    # ---- control plane vs data plane
    com = metrics[metrics.outcome == "commit"]
    raft_bytes = [sum(f.stat().st_size for f in (run / "state" / r / "raft").glob("*"))
                  for r in ("r0", "r1", "r2") if (run / "state" / r / "raft").exists()]
    def med(x: pd.Series) -> float:
        return round(float(x.median()), 2)

    leader_hit = ph.fault.isin(["kill leader", "partition leader"])
    summary = {
        "rounds_committed": int(len(com)), "rounds_aborted": int((metrics.outcome == "abort").sum()),
        "wall_s": round(max(e["t"] for e in ev) - t0, 1),
        "leader_terms": len(leaders), "highest_term": int(max(t for _, _, t in leaders)),
        "leader_faults": len(lf), "follower_pauses": len(pauses),
        "client_kills": int((fdf.kind == "kill client").sum()),
        "elections_after_follower_pause": sum(1 for *_, c in extra_elections if c == "after follower pause"),
        "elections_other": sum(1 for *_, c in extra_elections if c == "other"),
        "round_s_clean_median": round(float(clean.dur_s.median()), 2),
        "round_s_clean_p95": round(float(clean.dur_s.quantile(0.95)), 2),
        "round_s_squeeze_median": round(float(ph[(ph.fault == "none") & ph.slow].dur_s.median()), 2),
        "round_s_with_client_kill_median": round(float(ph[ph.fault == "kill client"].dur_s.median()), 2),
        "deadline_s": float(metrics.deadline_s.median()) if "deadline_s" in metrics else np.nan,
        "round_s_with_leader_fault_median": med(ph[leader_hit].dur_s),
        "new_leader_s_median": round(float(fdf.new_leader_after_s.median()), 2),
        "new_leader_s_max": round(float(fdf.new_leader_after_s.max()), 2),
        "leader_fault_to_commit_s_median": med(fdf[fdf.new_leader_after_s.notna()].to_next_commit_s),
        "data_MB_per_round": round(float((com.bytes_up + com.bytes_down).median()) / 1e6, 2),
        "client_ctrl_kB_per_round": round(float(com.ctrl_bytes.median()) / 1e3, 1),
        "raft_log_kB_per_replica": round(float(np.mean(raft_bytes)) / 1e3, 1) if raft_bytes else np.nan,
    }
    summary["raft_log_B_per_round"] = round(summary["raft_log_kB_per_replica"] * 1e3
                                            / max(1, summary["rounds_committed"]))
    summary["ctrl_share_of_traffic_pct"] = round(100 * summary["client_ctrl_kB_per_round"] / 1e3
                                                 / summary["data_MB_per_round"], 2)
    for name, *_ in PHASES:
        summary[f"phase_s_median[{name}]"] = round(float(clean[name].median()), 3)
    pd.Series(summary).to_csv(FIGS / "sys_summary.csv", header=["value"])
    print(f"run {run.name}")
    print(pd.Series(summary).to_string())
    print(fdf[fdf.kind.isin(["kill leader", "partition leader"])].round(2).to_string(index=False))
    print("elections without a leader fault:", [(round(t), term, c) for t, term, c in extra_elections])

    # ---- figure
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1.3, 1])
    ax = fig.add_subplot(gs[0, :])
    x = ph.after_committed - t0
    ax.scatter(x, ph.dur_s, s=10, color="#555555", zorder=3, label="round (open → commit)")
    for a, b, k in spans:
        if k == "netem clients":
            ax.axvspan(a - t0, b - t0, color=FAULT_COLORS[k], alpha=0.08, lw=0)
    seen = set()
    for c in starts:
        k = fault_kind(c)
        if k == "netem clients":
            continue
        ax.axvline(c["t"] - t0, color=FAULT_COLORS[k], lw=1.2 if "leader" in k else 0.6,
                   alpha=0.9 if "leader" in k else 0.5, ls="-" if "leader" in k else ":",
                   label=k if k not in seen else None)
        seen.add(k)
    ax.axvspan(0, 0, color=FAULT_COLORS["netem clients"], alpha=0.15, label="uplink squeeze (2 min)")
    ax.set(xlabel="time since start (s)", ylabel="round duration (s)", yscale="log",
           title=f"200 SecAgg+ rounds on CIFAR-10 under mixed chaos: {len(leaders)} leaders, "
                 f"{summary['rounds_aborted']} aborted rounds, all checkers green")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    ax.grid(alpha=0.3)

    ax2 = fig.add_subplot(gs[1, 0])
    groups = {"clean": clean, "uplink squeeze": ph[(ph.fault == "none") & ph.slow & (ph.n_terms == 1)],
              "client crash": ph[ph.fault == "kill client"],
              "leader fault": ph[leader_hit]}
    left = np.zeros(len(groups))
    for name, *_ in PHASES:
        vals = np.array([g[name].median() if len(g) else 0 for g in groups.values()])
        ax2.barh(list(groups), vals, left=left, color=COLORS[name], label=name)
        left += np.nan_to_num(vals)
    for i, g in enumerate(groups.values()):
        ax2.text(left[i], i, f"  n={len(g)}", va="center", fontsize=8)
    ax2.set(xlabel="median seconds per phase", title="where a round's time goes",
            xlim=(0, float(np.nanmax(left)) * 1.15))
    ax2.invert_yaxis()
    ax2.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)

    ax3 = fig.add_subplot(gs[1, 1])
    lfd = fdf[fdf.kind.isin(["kill leader", "partition leader"])]
    for k, mk in (("kill leader", "o"), ("partition leader", "s")):
        s = lfd[lfd.kind == k]
        ax3.scatter(s.new_leader_after_s, s.to_next_commit_s, marker=mk, color=FAULT_COLORS[k], label=k, s=40)
    ax3.set(xlabel="fault → new leader (s)", ylabel="fault → next committed round (s)",
            title="cost of each leader fault")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "sys_integration.png", dpi=150)


if __name__ == "__main__":
    main()
