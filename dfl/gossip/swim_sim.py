"""Discrete-event simulator for dfl.gossip.swim (E13 membership): detection time, false positives
and dissemination time against message loss and churn.

    python -m dfl.gossip.swim_sim --nodes 32 --loss 0 0.05 0.1 0.2 --churn 0 2 --seeds 5 \
        --duration-s 180 [--config experiments/e13/churn.yaml] [--workers 8] [--name e13_swim]

Each seed builds a statically bootstrapped group on a simulated clock. Every message is lost with
probability `loss` and otherwise delayed uniformly in `delay_ms`. Faults:
  crash_at_ms   crash a random member at these times (it stays down)
  churn         cluster-wide crashes per minute (Poisson); a crashed member restarts after
                `down_ms` with its incarnation + 1 (persisted, as a real member would on disk)
                and rejoins through a random live member

Measured per crash (ground truth vs. what members believe):
  first_suspect_ms  crash -> first member marks it SUSPECT
  first_dead_ms     crash -> first member marks it DEAD (detection time)
  all_dead_ms       crash -> every live member has it DEAD
  dissem_ms         all_dead - first_dead (spread of the confirmation)
per restart:
  join_spread_ms    rejoin -> every live member sees its new incarnation ALIVE
and false positives: SUSPECT / DEAD declared about a member that is actually up (at its current
incarnation). A false SUSPECT is refuted; a false DEAD removes a healthy member until it refutes.
"""

from __future__ import annotations

import argparse
import heapq
import random
import sys
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from dfl.gossip.swim import Join, JoinReply, Status, SwimConfig, SwimCore


@dataclass
class SwimSimConfig:
    nodes: int = 16
    duration_ms: int = 60_000
    tick_ms: int = 10
    delay_ms: tuple[int, int] = (1, 20)
    loss: float = 0.0
    crash_at_ms: tuple[int, ...] = ()
    churn_per_min: float = 0.0
    down_ms: tuple[int, int] = (5_000, 20_000)
    warmup_ms: int = 3_000          # no churn before this
    swim: SwimConfig = field(default_factory=SwimConfig)


@dataclass(order=True)
class _Ev:
    t: int
    seq: int
    kind: str = field(compare=False)
    data: tuple = field(compare=False)


class SwimSim:
    def __init__(self, seed: int, sc: SwimSimConfig):
        self.seed, self.sc = seed, sc
        self.rng = random.Random(seed)
        self.ids = [f"m{i:03d}" for i in range(sc.nodes)]
        self.addrs = {m: f"sim:{m}" for m in self.ids}
        self.inc = {m: 0 for m in self.ids}                 # incarnation at the start of the current life
        self.nodes: dict[str, SwimCore | None] = {
            m: SwimCore.with_members(m, self.addrs, random.Random(self.rng.random()), sc.swim) for m in self.ids}
        self.now = 0
        self.q: list[_Ev] = []
        self.seq = 0
        self.msgs = 0
        self.lost = 0
        self.crashes: list[dict] = []    # one record per crash
        self.joins: list[dict] = []      # one record per restart
        self.fp_suspect: set[tuple[str, int]] = set()   # (member, incarnation) wrongly suspected
        self.fp_dead: set[tuple[str, int]] = set()
        self.up_ms = 0                   # member-milliseconds of uptime, for the FP rate

    def _push(self, t: int, kind: str, *data) -> None:
        self.seq += 1
        heapq.heappush(self.q, _Ev(t, self.seq, kind, data))

    def up(self) -> list[str]:
        return [m for m, n in self.nodes.items() if n is not None]

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        sc = self.sc
        for t in range(0, sc.duration_ms, sc.tick_ms):
            self._push(t, "tick")
        for t in sc.crash_at_ms:
            self._push(int(t), "crash", None)
        if sc.churn_per_min > 0:
            self._push(sc.warmup_ms + self._exp_gap(), "churn")
        while self.q:
            ev = heapq.heappop(self.q)
            if ev.t >= sc.duration_ms:
                break
            if ev.kind == "tick":
                self.up_ms += sc.tick_ms * len(self.up())
            self.now = ev.t
            getattr(self, f"_ev_{ev.kind}")(*ev.data)
            self._flush()
            if ev.kind == "tick":
                self._check_progress()
        return self.summary()

    def _exp_gap(self) -> int:
        return max(1, int(self.rng.expovariate(self.sc.churn_per_min / 60_000.0)))

    # ------------------------------------------------------------------ events
    def _ev_tick(self) -> None:
        for n in self.nodes.values():
            if n is not None:
                n.tick(self.now)

    def _ev_deliver(self, src: str, dst: str, msg) -> None:
        n = self.nodes.get(dst)
        if n is None:
            self.lost += 1
            return
        n.receive(self.now, src, msg)

    def _ev_crash(self, victim: str | None, restart: bool = False) -> None:
        up = self.up()
        if len(up) <= 2:
            return
        victim = victim or self.rng.choice(up)
        if self.nodes[victim] is None:
            return
        node = self.nodes[victim]
        self.nodes[victim] = None
        self.crashes.append({"member": victim, "inc": self.inc[victim], "t": self.now,
                             "first_suspect": None, "first_dead": None, "all_dead": None, "censored": False})
        self.inc[victim] = node.incarnation  # refutations may have raised it; it is persisted
        if restart:
            self._push(self.now + self.rng.randint(*self.sc.down_ms), "restart", victim)

    def _ev_churn(self) -> None:
        self._ev_crash(None, restart=True)
        self._push(self.now + self._exp_gap(), "churn")

    def _ev_restart(self, m: str) -> None:
        if self.nodes[m] is not None:
            return
        for c in self.crashes:
            if c["member"] == m and c["all_dead"] is None:
                c["censored"] = True  # back before everyone noticed it was gone
        self.inc[m] += 1
        node = SwimCore(m, self.addrs[m], random.Random(self.rng.random()), self.sc.swim, self.inc[m])
        self.nodes[m] = node
        seed = self.rng.choice([u for u in self.up() if u != m])
        node.join(seed, self.addrs[seed])
        self.joins.append({"member": m, "inc": self.inc[m], "t": self.now, "spread": None})

    # ------------------------------------------------------------------ plumbing and oracle
    def _flush(self) -> None:
        sc, r = self.sc, self.rng
        for mid, n in self.nodes.items():
            if n is None:
                continue
            for t, kind, member, inc in n.take_events():
                self._on_event(t, kind, member, inc)
            for dst, msg in n.take_messages():
                self.msgs += 1
                # Join is a TCP-like request with retries in deployment; loss only hits SWIM traffic
                if not isinstance(msg, (Join, JoinReply)) and r.random() < sc.loss:
                    self.lost += 1
                    continue
                self._push(self.now + r.randint(*sc.delay_ms), "deliver", mid, dst, msg)

    def _on_event(self, t: int, kind: str, member: str, inc: int) -> None:
        if kind not in ("suspect", "dead"):
            return
        if self.nodes.get(member) is not None and inc >= self.inc[member]:
            (self.fp_suspect if kind == "suspect" else self.fp_dead).add((member, inc))
            return
        for c in self.crashes:  # about the life that crashed: the latest crash of this member
            if c["member"] == member and inc >= c["inc"] and not c["censored"]:
                key = "first_suspect" if kind == "suspect" else "first_dead"
                if c[key] is None:
                    c[key] = t - c["t"]
                if kind == "dead" and c["first_suspect"] is None:
                    c["first_suspect"] = t - c["t"]

    def _check_progress(self) -> None:
        live = [n for n in self.nodes.values() if n is not None]
        for c in self.crashes:
            if c["all_dead"] is not None or c["censored"] or c["first_dead"] is None:
                continue
            if all(n.status_of(c["member"]) in (None, Status.DEAD) for n in live):
                c["all_dead"] = self.now - c["t"]
        for j in self.joins:
            if j["spread"] is not None or self.nodes[j["member"]] is None or self.inc[j["member"]] != j["inc"]:
                continue
            m = j["member"]
            if all(n.member_id == m or (n.members.get(m) is not None and n.members[m].incarnation >= j["inc"]
                                        and n.members[m].status == Status.ALIVE) for n in live):
                j["spread"] = self.now - j["t"]

    def summary(self) -> dict:
        def stat(vals: list) -> float:
            vals = [v for v in vals if v is not None]
            return float(np.mean(vals)) if vals else float("nan")

        # a crash too close to the end to be confirmed in time is not scored as undetected
        horizon = self.sc.duration_ms - (self.sc.swim.suspect_ms + 2 * (self.sc.nodes - 1) * self.sc.swim.period_ms)
        crashes = [c for c in self.crashes if not c["censored"] and (c["first_dead"] is not None or c["t"] <= horizon)]
        dissem = [c["all_dead"] - c["first_dead"] for c in crashes if c["all_dead"] is not None]
        hours = self.up_ms / 3_600_000.0
        return {
            "seed": self.seed, "nodes": self.sc.nodes, "loss": self.sc.loss, "churn_per_min": self.sc.churn_per_min,
            "duration_ms": self.sc.duration_ms, "suspect_ms": self.sc.swim.suspect_ms,
            "period_ms": self.sc.swim.period_ms,
            "crashes": len(self.crashes), "crashes_scored": len(crashes),
            "undetected": sum(c["first_dead"] is None for c in crashes),
            "first_suspect_ms": stat([c["first_suspect"] for c in crashes]),
            "first_dead_ms": stat([c["first_dead"] for c in crashes]),
            "all_dead_ms": stat([c["all_dead"] for c in crashes]),
            "dissem_ms": stat(dissem),
            "joins": len(self.joins),
            "join_spread_ms": stat([j["spread"] for j in self.joins]),
            "fp_suspect": len(self.fp_suspect), "fp_dead": len(self.fp_dead),
            "fp_dead_per_member_hour": len(self.fp_dead) / hours if hours else float("nan"),
            "msgs": self.msgs, "lost": self.lost,
            "msgs_per_member_s": self.msgs / max(self.up_ms / 1000.0, 1e-9),
            "first_dead_list": [c["first_dead"] for c in crashes],
            "all_dead_list": [c["all_dead"] for c in crashes],
        }


def run_seed(seed: int, sc: SwimSimConfig) -> dict:
    return SwimSim(seed, sc).run()


def _worker(args: tuple[int, SwimSimConfig]) -> dict:
    return run_seed(*args)


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="YAML with a gossip.swim block and optional swim_sim block")
    ap.add_argument("--nodes", type=int, nargs="+")
    ap.add_argument("--loss", type=float, nargs="+")
    ap.add_argument("--churn", type=float, nargs="+", help="cluster-wide crashes per minute")
    ap.add_argument("--suspect-s", type=float, nargs="+", help="suspicion timeouts to sweep")
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--duration-s", type=float)
    ap.add_argument("--crash-at-s", type=float, nargs="*", help="scheduled crashes (no restart)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-log", action="store_true", help="print only, write no run directory")
    a = ap.parse_args(argv)

    file_cfg: dict = {}
    if a.config:
        from dfl.config import load_config

        file_cfg = load_config(a.config)
    sim = dict(file_cfg.get("swim_sim") or {})
    swim = SwimConfig.from_cfg((file_cfg.get("gossip") or {}).get("swim") or {})
    nodes = a.nodes or sim.get("nodes", [16])
    losses = a.loss if a.loss is not None else sim.get("loss", [0.0])
    churns = a.churn if a.churn is not None else sim.get("churn_per_min", [0.0])
    seeds = a.seeds or int(sim.get("seeds", 3))
    duration_ms = int(1000 * (a.duration_s or float(sim.get("duration_s", 120))))
    suspects = a.suspect_s or sim.get("suspect_s") or [swim.suspect_ms / 1000]
    crash_at = a.crash_at_s if a.crash_at_s is not None else sim.get("crash_at_s", [10.0])
    base = SwimSimConfig(duration_ms=duration_ms, swim=swim,
                         delay_ms=tuple(sim.get("delay_ms", (1, 20))),
                         down_ms=tuple(int(1000 * x) for x in sim.get("down_s", (5, 20))),
                         crash_at_ms=tuple(int(1000 * t) for t in crash_at))
    jobs = []
    for n in [nodes] if isinstance(nodes, int) else nodes:
        for loss in losses:
            for churn in churns:
                for sus in suspects:
                    sc = replace(base, nodes=int(n), loss=float(loss), churn_per_min=float(churn),
                                 swim=replace(swim, suspect_ms=int(1000 * float(sus))))
                    jobs += [(s, sc) for s in range(a.first, a.first + seeds)]
    if a.workers > 1:
        from multiprocessing import Pool

        with Pool(a.workers) as pool:
            rows = pool.map(_worker, jobs)
    else:
        rows = [_worker(j) for j in jobs]

    run = None
    if not a.no_log:
        from dfl.runs import Run

        cfg = {"name": a.name or sim.get("name") or "e13_swim", "seed": a.first, "kind": "swim_sim",
               "swim": asdict(swim), "swim_sim": {"nodes": nodes, "loss": losses, "churn_per_min": churns,
                                                   "seeds": seeds, "suspect_s": suspects, "duration_ms": duration_ms,
                                                   "crash_at_ms": list(base.crash_at_ms),
                                                   "delay_ms": list(base.delay_ms), "down_ms": list(base.down_ms)}}
        run = Run(cfg)
    print(f"{'N':>4} {'loss':>5} {'churn':>5} {'sus_s':>5} {'seed':>4} {'crash':>5} {'susp_s':>7} {'dead_s':>7} "
          f"{'all_s':>7} {'join_s':>7} {'fpS':>4} {'fpD':>4} {'msg/s':>6}")
    for r in rows:
        print(f"{r['nodes']:>4} {r['loss']:>5.2f} {r['churn_per_min']:>5.1f} {r['suspect_ms'] / 1000:>5.1f} "
              f"{r['seed']:>4} {r['crashes']:>5} {r['first_suspect_ms'] / 1000:>7.2f} "
              f"{r['first_dead_ms'] / 1000:>7.2f} {r['all_dead_ms'] / 1000:>7.2f} "
              f"{r['join_spread_ms'] / 1000:>7.2f} {r['fp_suspect']:>4} {r['fp_dead']:>4} "
              f"{r['msgs_per_member_s']:>6.2f}")
        if run is not None:
            run.log(r)
    if run is not None:
        run.finish(rows=len(rows))
        print(f"-> {run.dir}")
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
