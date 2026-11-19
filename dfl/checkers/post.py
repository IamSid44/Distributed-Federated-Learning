"""Post-run invariant checkers C1 to C10 (workflow section 10).

    python -m dfl.checkers.post RUN_DIR [RUN_DIR ...] [--state-dir DIR] [--skew-ms MS]

Reads only what a deployed run leaves behind: each replica's Raft log (or the single-node
log), the coordinator's submission audit and events, the clients' event logs (including
their share reveals), and the blob store. Writes RUN_DIR/checks.json and prints a table.

Which Raft entries were committed? A dying leader can leave entries in its own log that
never committed, so the checker trusts only the longest prefix on which a majority of
replicas agree (same index and term). At the end of a successful run the final leader has
committed an entry of its own term, so by log matching that prefix is exactly what committed.

Where state lives: --state-dir if given, else RUN_DIR/state when it exists (the layout that
dfl.deploy.collect merge builds), else the config's deploy.state_dir. Blobs are read from the
sibling blobs/ directory. Event and audit files are globbed (coordinator_events*.jsonl,
submissions*.jsonl), so per-node copies may sit side by side. ChaosMark log entries (committed
failpoint firings) are not round transitions and are skipped by the replay. --skew-ms widens the
C5 deadline comparison when the accepting leader's clock may differ from the opening leader's.

  C1  at most one leader per term                       coordinator events
  C2  an update counts only in its round, at most once  replayed log + audit
  C3  applied delta = aggregate of the logged inputs    blobs (plain: recomputed from updates;
                                                        SecAgg: new model = base + lr * result)
  C4  every replica that applied round r has the same model hash   per-replica logs
  C5  late or stale-term uploads never accepted         audit vs logged deadlines and terms
  C6  a round commits only with >= K contributing inputs           replayed log
  C7  no client reveals both share types for one peer in a round   client reveal events
  C8  masked sum = plain sum                            N/A here: the plain inputs are never logged
                                                        (that is the point); tests/test_secagg.py
  C9  unmasking only after the survivor sets are committed         events vs log indices
  C10 same config and seed => same final model hash     across runs given on the command line
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import yaml

from dfl.blobstore.store import BlobStore
from dfl.common.serialize import bytes_to_vector
from dfl.coordinator.state import Phase, RoundStateMachine
from dfl.interfaces import RoundContext, WeightedInput
from dfl.plugins.aggregators import build_aggregator
from dfl.proto import fl_pb2 as pb

PASS, FAIL, NA = "pass", "FAIL", "n/a"


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _jsonl_glob(d: Path, pattern: str) -> list[dict]:
    rows = [e for f in sorted(d.glob(pattern)) for e in _jsonl(f)]
    return sorted(rows, key=lambda e: e.get("t", 0.0))


class RunView:
    def __init__(self, run_dir: Path, state_dir: Path | None = None, skew_ms: float = 0.0):
        self.dir = Path(run_dir)
        self.cfg = yaml.safe_load((self.dir / "config.yaml").read_text())
        self.meta = json.loads((self.dir / "meta.json").read_text()) if (self.dir / "meta.json").exists() else {}
        if state_dir is None:
            state_dir = self.dir / "state" if (self.dir / "state").is_dir() else Path(self.cfg["deploy"]["state_dir"])
        self.state_dir = Path(state_dir)
        self.skew_ms = float(skew_ms)
        self.events = _jsonl_glob(self.dir, "coordinator_events*.jsonl")
        self.audit = _jsonl_glob(self.dir, "submissions*.jsonl")
        self.client_events = [e for f in sorted((self.state_dir / "clients").glob("*.jsonl")) for e in _jsonl(f)]
        self.logs = self._read_logs()          # replica -> [(term, command bytes)]
        self.committed = self._majority_prefix()
        self.sm, self.index_of = self._replay(self.committed)
        procs = self.state_dir.parent
        self.blobs = [BlobStore(p) for p in sorted((procs / "blobs").glob("b*"))]

    def _read_logs(self) -> dict[str, list[tuple[int, bytes]]]:
        from dfl.raft.storage import read_log_readonly

        out = {}
        for raft_dir in sorted(self.state_dir.glob("*/raft")):  # read-only: replicas may still be running
            out[raft_dir.parent.name] = [(e.term, e.command) for e in read_log_readonly(raft_dir)]
        single = self.state_dir / "coordinator" / "log.bin"
        if not out and single.exists():
            from dfl.coordinator.log import LocalLog

            data, off, entries = single.read_bytes(), 0, []
            hdr = LocalLog._HDR
            while off + hdr.size <= len(data):
                (n,) = hdr.unpack_from(data, off)
                if off + hdr.size + n > len(data):
                    break  # an entry still being written
                entries.append((1, data[off + hdr.size: off + hdr.size + n]))
                off += hdr.size + n
            out["coord-1"] = entries
        return out

    def _majority_prefix(self) -> list[tuple[int, bytes]]:
        logs = list(self.logs.values())
        if len(logs) == 1:
            return logs[0]
        need = len(logs) // 2 + 1
        prefix = []
        for i in range(max((len(x) for x in logs), default=0)):
            votes: dict[tuple[int, bytes], int] = defaultdict(int)
            for x in logs:
                if i < len(x):
                    votes[x[i]] += 1
            best = max(votes.items(), key=lambda kv: kv[1], default=(None, 0))
            if best[1] < need:
                break
            prefix.append(best[0])
        return prefix

    @staticmethod
    def _replay(entries) -> tuple[RoundStateMachine, dict[tuple[int, str, int], int]]:
        sm = RoundStateMachine()
        index_of = {}
        for i, (_term, cmd) in enumerate(entries, 1):
            if not cmd:
                continue  # leader no-op
            c = pb.RoundCommand.FromString(cmd)
            kind = c.WhichOneof("cmd")
            if kind is None or kind == "chaos":
                continue  # ChaosMark: a committed failpoint firing, not a round transition
            body = getattr(c, kind)
            if sm.apply(i, c):
                index_of[(body.round_id, kind, getattr(body, "group_id", 0))] = i
        return sm, index_of

    def blob(self, sha: str) -> bytes | None:
        for b in self.blobs:
            if b.has(sha):
                return b.get(sha)
        return None


# ---------------------------------------------------------------- checks
def c1(v: RunView):
    leaders = defaultdict(set)
    for e in v.events:
        if e["event"] == "became_leader":
            leaders[e["term"]].add(e["node"])
    bad = {t: sorted(n) for t, n in leaders.items() if len(n) > 1}
    return (FAIL, f"terms with two leaders: {bad}") if bad else (PASS, f"{len(leaders)} terms, one leader each")


def c2(v: RunView):
    seen = defaultdict(int)
    for e in v.audit:
        if e["status"] == "ACCEPTED":
            seen[(e["round_id"], e["client_id"])] += 1
    dup = [k for k, n in seen.items() if n > 1]
    for r in v.sm.rounds.values():
        if len(set(r.accepted)) != len(r.accepted):
            dup.append((r.round_id, "log"))
    if dup:
        return FAIL, f"counted twice: {dup[:5]}"
    total = sum(len(r.accepted) for r in v.sm.rounds.values() if r.phase == Phase.COMMITTED)
    return PASS, f"{total} accepted updates in committed rounds, each once"


def c3(v: RunView):
    lr = float(v.cfg["aggregation"]["server_lr"])
    agg = build_aggregator(v.cfg["aggregation"])
    is_async = bool(v.cfg.get("async", {}).get("enabled", False))
    exponent = float(v.cfg.get("async", {}).get("staleness_exponent", 0.5))
    if is_async:
        from dfl.workloads import staleness_scale
    checked = 0
    for r in sorted(v.sm.rounds.values(), key=lambda x: x.round_id):
        if r.phase != Phase.COMMITTED:
            continue
        base, new, res = v.blob(r.base_model_hash), v.blob(r.model_hash), v.blob(r.result_hash)
        if None in (base, new, res):
            return NA, f"round {r.round_id}: blobs garbage-collected or missing"
        base_v, new_v, res_v = (bytes_to_vector(x) for x in (base, new, res))
        if not torch.equal(new_v, base_v + lr * res_v):
            return FAIL, f"round {r.round_id}: new model != base + lr * logged aggregate"
        if not r.secagg:  # recompute the aggregate from the logged accepted updates
            inputs = []
            for c, a in sorted(r.accepted.items()):
                vec = bytes_to_vector(v.blob(a.update_hash))
                tau = r.staleness(a.base_round, v.sm.rounds) if is_async else 0
                if tau:  # async FedBuff: the leader scales a stale update by s(tau), as in _plain_inputs
                    vec = vec * staleness_scale(tau, exponent)
                inputs.append(WeightedInput(c, vec, a.weight))
            again = agg.aggregate(inputs, RoundContext(r.round_id, int(v.cfg["seed"]), base_v, v.cfg))
            if not torch.equal(again, res_v):
                return FAIL, f"round {r.round_id}: recomputed aggregate differs from the logged one"
        checked += 1
    return PASS, f"{checked} committed rounds verified bit-exactly"


def c4(v: RunView):
    if len(v.logs) < 2:
        return NA, "single replica"
    per = {}
    for node, entries in v.logs.items():
        sm, _ = RunView._replay(entries[: len(v.committed)])
        per[node] = {rid: r.model_hash for rid, r in sm.rounds.items() if r.phase == Phase.COMMITTED}
    rounds = set().union(*(set(x) for x in per.values()))
    bad = [rid for rid in rounds if len({p[rid] for p in per.values() if rid in p}) > 1]
    return (FAIL, f"replicas disagree on rounds {sorted(bad)}") if bad else \
        (PASS, f"{len(per)} replicas agree on {len(rounds)} committed model hashes")


def c5(v: RunView):
    skew = float(getattr(v, "skew_ms", 0.0))
    bad = []
    for e in v.audit:
        if e["status"] != "ACCEPTED":
            continue
        r = v.sm.rounds.get(e["round_id"])
        if r is None:
            continue
        if e["t"] * 1000 > r.deadline_unix_ms + 1 + skew:
            bad.append((e["round_id"], e["client_id"], "after deadline"))
        if e["fence_term"] < e["term"]:
            bad.append((e["round_id"], e["client_id"], "stale term"))
    for r in v.sm.rounds.values():  # the log's own arrival stamps (leader clock), when present
        for cid, a in r.accepted.items():
            if getattr(a, "arrival_ms", 0) and a.arrival_ms > r.deadline_unix_ms + 1 + skew:
                bad.append((r.round_id, cid, "logged arrival after deadline"))
    late = sum(1 for e in v.audit if e["status"] in ("REJECTED_LATE", "REJECTED_STALE_TERM"))
    tol = f" (skew tolerance {skew:g} ms)" if skew else ""
    return (FAIL, f"accepted late or stale: {bad[:5]}{tol}") if bad else \
        (PASS, f"0 late/stale accepted; {late} correctly rejected{tol}")


def c6(v: RunView):
    k = int(v.cfg["round"]["min_participants"])
    bad = []
    for r in v.sm.rounds.values():
        if r.phase != Phase.COMMITTED:
            continue
        n = sum(len(g["survivors"]) for g in r.groups.values() if len(g["survivors"] or []) >= g["threshold"]) \
            if r.secagg else len(r.accepted)
        if n < k:
            bad.append((r.round_id, n))
    return (FAIL, f"committed below K={k}: {bad}") if bad else (PASS, f"every commit had >= K={k} inputs")


def c7(v: RunView):
    revealed = defaultdict(dict)  # (client, round) -> peer -> kind
    bad = []
    for e in v.client_events:
        if e.get("kind") != "reveal":
            continue
        key = (e["client_id"], e["round_id"])
        for kind, peers in (("b", e["b"]), ("s", e["s"])):
            for p in peers:
                prev = revealed[key].setdefault(p, kind)
                if prev != kind:
                    bad.append((*key, p))
    if not any(r.secagg for r in v.sm.rounds.values()):
        return NA, "no SecAgg rounds"
    refused = sum(1 for e in v.client_events if e.get("kind") == "reveal_refused")
    return (FAIL, f"both share types revealed: {bad[:5]}") if bad else \
        (PASS, f"{sum(len(x) for x in revealed.values())} reveals, never both types; {refused} refusals")


def c8(v: RunView):
    if not any(r.secagg for r in v.sm.rounds.values()):
        return NA, "no SecAgg rounds; plain aggregates are recomputed bit-exactly by C3"
    return NA, "plain inputs of masked rounds are never logged; enforced by tests/test_secagg.py"


def c9(v: RunView):
    sends = [e for e in v.events if e["event"] == "unmask_request_sent"]
    if not sends:
        return NA, "no unmask requests"
    bad = []
    for e in sends:
        idx = v.index_of.get((e["round_id"], "survivors", e["group"]))
        if idx is None or e["applied_index"] < idx:
            bad.append((e["round_id"], e["group"], e["applied_index"], idx))
    return (FAIL, f"unmask before survivors committed: {bad[:5]}") if bad else \
        (PASS, f"{len(sends)} unmask requests, all after their survivor sets committed")


def c10(views: list[RunView]):
    def core(cfg):
        keep = ("dataset", "split", "train", "aggregation", "rounds", "seed", "clients", "secagg", "round")
        return json.dumps({k: cfg.get(k) for k in keep}, sort_keys=True)

    groups = defaultdict(set)
    for v in views:
        if v.meta.get("final_model_sha256"):
            groups[core(v.cfg)].add(v.meta["final_model_sha256"])
    multi = {k: h for k, h in groups.items() if len(h) > 1}
    same = [k for k in groups if len(groups[k]) == 1]
    if not groups:
        return NA, "no finished runs"
    if multi:
        return FAIL, f"{len(multi)} config(s) produced different final models"
    return PASS, f"{len(same)} config group(s) over {len(views)} runs, one final model each"


CHECKS = {"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5, "C6": c6, "C7": c7, "C8": c8, "C9": c9}


def check_run(v: RunView) -> dict[str, tuple[str, str]]:
    out = {}
    for name, fn in CHECKS.items():
        try:
            out[name] = fn(v)
        except Exception as e:  # a checker crash is a failure to verify, reported as such
            out[name] = (FAIL, f"checker error: {type(e).__name__}: {e}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--state-dir", default=None, help="override where replica and client state lives")
    ap.add_argument("--skew-ms", type=float, default=0.0, help="C5: tolerated clock skew between leaders")
    a = ap.parse_args(argv)
    views = [RunView(Path(r), Path(a.state_dir) if a.state_dir else None, a.skew_ms) for r in a.runs]
    any_fail = False
    for v in views:
        res = check_run(v)
        (v.dir / "checks.json").write_text(json.dumps(res, indent=1))
        print(f"== {v.dir.name}")
        for name, (status, detail) in res.items():
            print(f"  {name:<4} {status:<5} {detail}")
            any_fail |= status == FAIL
    status, detail = c10(views)
    print(f"== across runs\n  C10  {status:<5} {detail}")
    any_fail |= status == FAIL
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
