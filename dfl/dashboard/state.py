"""Build the dashboard's live view of one deployed run from the files it is writing.

Read-only: the run directory (coordinator events, submissions audit, metrics) and the process
directory next to it (client event logs, chaos actions, Raft logs for the live checkers).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import yaml

from dfl.plugins.attacks import malicious_indices

POINTS = ["before_open", "after_open", "keys", "collecting", "after_deadline", "unmasking", "after_aggregated",
          "after_committed"]


class _Tail:
    """Incremental reader of a JSON-lines file (binary offsets, partial lines left for later)."""

    def __init__(self, path: Path):
        self.path, self.pos = path, 0

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open("rb") as f:
            f.seek(self.pos)
            for raw in f:
                if not raw.endswith(b"\n"):
                    break
                self.pos += len(raw)
                if raw.strip():
                    try:
                        out.append(json.loads(raw))
                    except json.JSONDecodeError:
                        pass
        return out


class RunState:
    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir)
        self.cfg = yaml.safe_load((self.dir / "config.yaml").read_text())
        self.state_dir = Path(self.cfg["deploy"]["state_dir"])
        self.procdir = self.state_dir.parent
        n = int(self.cfg["clients"]["n"])
        self.client_ids = [f"c{i:03d}" for i in range(n)]
        self.malicious = {f"c{i:03d}" for i in malicious_indices(self.cfg["attack"], n, int(self.cfg["seed"]))}
        self.attack_start = int(self.cfg["attack"].get("start_round", 0))
        reps = self.cfg["deploy"].get("replicas") or []
        self.nodes = {r["id"]: {"term": 0, "role": "follower", "alive": True} for r in reps} or \
            {"coordinator": {"term": 0, "role": "follower", "alive": True}}
        self.ev = _Tail(self.dir / "coordinator_events.jsonl")
        self.metrics = _Tail(self.dir / "metrics.jsonl")
        self.chaos_tail = _Tail(self.procdir / "chaos.jsonl")
        self.client_tails = {c: _Tail(self.state_dir / "clients" / f"{c}.jsonl") for c in self.client_ids}
        self.rows: list[dict] = []
        self.chaos: list[dict] = []
        self.phase = {"round_id": None, "point": None, "node": None, "t": None}
        self.clients = {c: {"status": "idle", "round": None, "last_t": None} for c in self.client_ids}
        self.checks: dict = {}
        self.checks_t: float | None = None
        self.leader: str | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        with self._lock:
            for e in self.ev.read():
                node = str(e.get("node"))
                st = self.nodes.setdefault(node, {"term": 0, "role": "follower", "alive": True})
                st["term"] = max(st["term"], int(e.get("term", 0)))
                st["alive"] = True
                if e["event"] == "became_leader":
                    # Highest term wins. A partitioned old leader keeps announcing itself in its old
                    # term; fencing makes it harmless, and the dashboard shows it as stale.
                    t = int(e.get("term", 0))
                    top = max((v["term"] for n2, v in self.nodes.items()
                               if n2 != node and v["role"] == "leader"), default=-1)
                    if t >= top:
                        for n2, v in self.nodes.items():
                            if n2 != node and v["role"] in ("leader", "stale leader"):
                                v["role"] = "stale leader" if v["alive"] and v["term"] < t else "follower"
                        st["role"], self.leader = "leader", node
                    else:
                        st["role"] = "stale leader"
                elif e["event"] == "lost_leadership":
                    st["role"] = "follower"
                    if self.leader == node:
                        self.leader = None
                elif e["event"] == "failpoint":
                    st["role"], st["alive"] = "down", False
                elif e["event"] == "phase" and node == self.leader:
                    self.phase = {"round_id": e["round_id"], "point": e["point"], "node": node, "t": e["t"]}
            for row in self.metrics.read():
                self.rows.append({k: row.get(k) for k in (
                    "round_id", "committed_round", "outcome", "accepted", "cohort", "late", "test_acc", "test_loss",
                    "asr", "bytes_up", "bytes_down", "wall_clock_s", "leader", "term")})
            for cid, tail in self.client_tails.items():
                for e in tail.read():
                    c = self.clients[cid]
                    c["last_t"] = e.get("t", c["last_t"])
                    if e.get("kind") == "crash":
                        c["dead"] = True
                    elif e.get("kind") == "round":
                        c["round"] = e["round_id"]
                        c["result"] = {"ACCEPTED": "uploaded", "DUPLICATE": "uploaded", "REJECTED_LATE": "late",
                                       "REJECTED_STALE_TERM": "late"}.get(e["status"], e["status"].lower())
            for a in self.chaos_tail.read():
                self.chaos.append(a)
                killed = a.get("killed") or ""
                if killed.startswith("client"):
                    self.clients[f"c{int(killed[6:]):03d}"]["dead"] = True
            cur, point = self.phase["round_id"], self.phase["point"]
            for cid, c in self.clients.items():
                c["byzantine"] = cid in self.malicious and (cur or 0) >= self.attack_start
                if c.get("dead"):
                    c["status"] = "dead"
                elif cur is not None and c["round"] == cur:
                    c["status"] = c.get("result", "uploaded")
                elif cur is not None and point in ("after_open", "keys", "collecting"):
                    c["status"] = "training"
                else:
                    c["status"] = "idle"

    def run_checkers(self) -> None:
        """Live mode of C1 to C9 on whatever the run has written so far (read-only)."""
        try:
            from dfl.checkers.post import RunView, check_run

            res = check_run(RunView(self.dir))
        except Exception as e:  # a run that has just started may not have enough to check yet
            res = {"error": ["n/a", f"{type(e).__name__}: {e}"]}
        with self._lock:
            self.checks, self.checks_t = res, time.time()

    def snapshot(self) -> dict:
        with self._lock:
            meta = {}
            if (self.dir / "meta.json").exists():
                try:
                    meta = json.loads((self.dir / "meta.json").read_text())
                except json.JSONDecodeError:
                    pass
            return {
                "run": self.dir.name, "finished": "finished" in meta, "rounds_target": int(self.cfg["rounds"]),
                "mode": "secagg" if self.cfg["secagg"]["enabled"] else "plain",
                "aggregator": self.cfg["aggregation"]["aggregator"], "k": int(self.cfg["round"]["min_participants"]),
                "attack": self.cfg["attack"]["name"], "workload": self.cfg.get("workload", "vision"),
                "epsilon": meta.get("epsilon"), "dp": self.cfg.get("dp", {}).get("mode", "off"),
                "nodes": self.nodes, "leader": self.leader, "phase": self.phase, "points": POINTS,
                "clients": self.clients, "rows": self.rows[-200:], "chaos": self.chaos[-30:],
                "checks": self.checks, "checks_t": self.checks_t, "now": time.time(),
            }


def latest_run(root: Path) -> Path | None:
    runs = [d for d in root.glob("*_deploy_*") if (d / "config.yaml").exists()]
    return max(runs, key=lambda d: d.stat().st_mtime, default=None)
