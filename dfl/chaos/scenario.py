"""Chaos scenarios: a seeded YAML timeline of faults.

    name: leader_kill
    seed: 7
    baseline: {delay_ms: 2, jitter_ms: 1}      # rule on every link for the whole run (optional)
    failpoints: [{round: 2, point: after_aggregated}]   # merged into chaos.failpoints by the planner
    duration_s: null                           # stop injecting after this many seconds (optional)
    timeline:
      - at: 20                                 # seconds after the first leader is seen
        action: kill
        target: leader
        restart_after: 3                       # seconds; "never" keeps it down; omitted: agent policy
      - at_round: 3                            # when the leader opens round >= 3
        action: partition
        target: leader
        mode: blackhole                        # blackhole (default) | reject
        for: 8                                 # seconds, then healed
      - every: 30                              # periodic; also start, until, count, jitter
        jitter: 5
        action: pause
        target: follower
        for: 4
      - every_rounds: 10                       # periodic in rounds; also start_round, count
        action: netem
        src: random_client                     # sending side (omitted: every node)
        dst: leader                            # receiving side (omitted: every endpoint)
        params: {delay_ms: 150, jitter_ms: 30, rate_kbit: 20000, loss: 0.01}
        for: 20
      - at_phase: {round: 4, phase: collecting}   # when the leader reaches that point of round 4
        action: netem
        src: proc:client2
        params: {delay_ms: 2000}
      - at_round: 1                            # compiled into the run config, not injected live
        action: byzantine
        attack: backdoor                       # dfl.plugins.attacks name
        clients: [3, 7]                        # or fraction: 0.15 (seeded pick, malicious_indices)
        params: {boost: 3.0}
      - at: 300
        action: heal                           # clear every fault rule, resume paused procs

Actions: netem | partition | kill | pause | restart | heal | byzantine. Targets (target, src, dst):
leader | follower | followers | random_client | clients | node:<host> | proc:<name> |
role:<role> | all. Triggers: exactly one of at, at_round, at_phase, every, every_rounds.

at_phase: {round: R, phase: P} fires once the leader logs the `phase` event (round R, point P;
P is one of PHASES, default after_open), or once any later round is seen, so a point this mode
never passes through (`keys` without SecAgg) cannot block the scenario. The engine learns phase
events from the coordinators' coordinator_events.jsonl through the node agents, so the fault lands
a poll interval (about 0.5 s) after the point. A process exit exactly at a point is a failpoint
(top-level `failpoints`), not a timeline event.

byzantine is not injected at run time: compile_attack() turns it into the run config's `attack`
section (attack.name / clients / fraction / params / start_round = the trigger's round), which the
planner adds to every process's overrides, as it does with `failpoints`; deployed clients then
attack from that round on, exactly. The engine only logs it (a zero-length chaos record) when the
round is reached. At most one byzantine event per scenario; its trigger must be at_round or at_phase.

Everything random (jitter, which follower or client) is drawn from a Random seeded by
(seed, purpose, event index, firing number), so a scenario replays identically given the same
cluster state.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from dfl.chaos.rules import PARTITIONS, Rule

ACTIONS = ("netem", "partition", "kill", "pause", "restart", "heal", "byzantine")
TRIGGERS = ("at", "at_round", "at_phase", "every", "every_rounds")
# the coordinator's failpoint locations, where every leader logs a `phase` event
PHASES = ("before_open", "after_open", "keys", "collecting", "after_deadline", "unmasking", "after_aggregated",
          "after_committed")
SELECTORS = ("leader", "follower", "followers", "random_client", "clients", "all")
PREFIXES = ("node:", "proc:", "role:")
EVENT_KEYS = {"action", "target", "src", "dst", "params", "mode", "for", "restart_after", "name",
              "jitter", "start", "until", "count", "start_round", "attack", "clients", "fraction", *TRIGGERS}
SCENARIO_KEYS = {"name", "seed", "baseline", "failpoints", "duration_s", "timeline", "description"}
DEFAULT_HORIZON_S = 6 * 3600.0


def rand(seed: int, *tag: Any) -> random.Random:
    """Deterministic stream per (seed, tag...); str seeding is stable across processes."""
    return random.Random("|".join(str(x) for x in (seed, *tag)))


def check_selector(s: str | None, where: str) -> None:
    if s is None:
        return
    if not isinstance(s, str) or not (s in SELECTORS or (s.startswith(PREFIXES) and s.split(":", 1)[1])):
        raise ValueError(f"{where}: bad target {s!r}; use one of {SELECTORS} or node:/proc:/role:<name>")


@dataclass
class Event:
    index: int
    action: str
    at: float | None = None
    at_round: int | None = None
    at_phase: tuple[int, str] | None = None   # (round, phase)
    every: float | None = None
    every_rounds: int | None = None
    jitter: float = 0.0
    start: float = 0.0
    until: float | None = None
    count: int | None = None
    start_round: int = 0
    target: str | None = None
    src: str | None = None
    dst: str | None = None
    params: dict = field(default_factory=dict)
    mode: str = "blackhole"
    duration: float | None = None      # `for`
    restart_after: float | None = None  # kill: None = agent policy, < 0 = stay down
    name: str = ""
    attack: str | None = None          # byzantine: attack name; clients or fraction pick the attackers
    clients: list[int] | None = None
    fraction: float | None = None

    @property
    def label(self) -> str:
        return self.name or f"e{self.index}_{self.action}"

    @property
    def round_based(self) -> bool:
        return self.at_round is not None or self.every_rounds is not None or self.at_phase is not None

    @property
    def trigger_round(self) -> int | None:
        """The round of an at_round / at_phase trigger."""
        return self.at_round if self.at_round is not None else (self.at_phase[0] if self.at_phase else None)


@dataclass
class Scenario:
    name: str
    seed: int
    events: list[Event]
    baseline: Rule | None = None
    failpoints: list[dict] = field(default_factory=list)
    duration_s: float | None = None
    description: str = ""


def parse_event(d: dict, index: int, default_trigger: dict | None = None) -> Event:
    where = f"timeline[{index}]"
    if not isinstance(d, dict):
        raise ValueError(f"{where}: must be a mapping")
    d = {**(default_trigger or {}), **d} if not any(k in d for k in TRIGGERS) else dict(d)
    bad = set(d) - EVENT_KEYS
    if bad:
        raise ValueError(f"{where}: unknown keys {sorted(bad)}")
    action = d.get("action")
    if action not in ACTIONS:
        raise ValueError(f"{where}: action must be one of {ACTIONS}, got {action!r}")
    trig = [k for k in TRIGGERS if d.get(k) is not None]
    if len(trig) != 1:
        raise ValueError(f"{where}: exactly one trigger of {TRIGGERS} required, got {trig}")
    ra = d.get("restart_after")
    if ra == "never":
        ra = -1.0
    ap = d.get("at_phase")
    if ap is not None:
        if not isinstance(ap, dict) or "round" not in ap or set(ap) - {"round", "phase"}:
            raise ValueError(f"{where}: at_phase is {{round: R, phase: P}}, got {ap!r}")
        ap = (int(ap["round"]), str(ap.get("phase", "after_open")))
        if ap[1] not in PHASES:
            raise ValueError(f"{where}: at_phase.phase must be one of {PHASES}, got {ap[1]!r}")
    ev = Event(index=index, action=action,
               at=None if d.get("at") is None else float(d["at"]),
               at_round=None if d.get("at_round") is None else int(d["at_round"]),
               at_phase=ap,
               every=None if d.get("every") is None else float(d["every"]),
               every_rounds=None if d.get("every_rounds") is None else int(d["every_rounds"]),
               jitter=float(d.get("jitter", 0.0)), start=float(d.get("start", 0.0)),
               until=None if d.get("until") is None else float(d["until"]),
               count=None if d.get("count") is None else int(d["count"]),
               start_round=int(d.get("start_round", 0)),
               target=d.get("target"), src=d.get("src"), dst=d.get("dst"), params=dict(d.get("params") or {}),
               mode=str(d.get("mode", "blackhole")),
               duration=None if d.get("for") is None else float(d["for"]),
               restart_after=None if ra is None else float(ra), name=str(d.get("name", "")),
               attack=None if d.get("attack") is None else str(d["attack"]),
               clients=None if d.get("clients") is None else [int(c) for c in d["clients"]],
               fraction=None if d.get("fraction") is None else float(d["fraction"]))
    if ev.every is not None and ev.every <= 0 or ev.every_rounds is not None and ev.every_rounds <= 0:
        raise ValueError(f"{where}: every / every_rounds must be > 0")
    if ev.jitter < 0 or (ev.duration is not None and ev.duration < 0):
        raise ValueError(f"{where}: jitter and for must be >= 0")
    for k in ("target", "src", "dst"):
        check_selector(getattr(ev, k), f"{where}.{k}")
    byz_keys = [k for k in ("attack", "clients", "fraction") if d.get(k) is not None]
    if action == "byzantine":
        if ev.at_round is None and ev.at_phase is None:
            raise ValueError(f"{where}: byzantine is compiled into the config: its trigger must be at_round or "
                             "at_phase")
        if not ev.attack or ev.attack == "none":
            raise ValueError(f"{where}: byzantine needs attack: <name>")
        if (ev.clients is None) == (ev.fraction is None):
            raise ValueError(f"{where}: byzantine needs exactly one of clients: [..] or fraction")
        if any(k in d for k in ("target", "src", "dst", "for")):
            raise ValueError(f"{where}: byzantine takes attack, clients | fraction, params (no target / for)")
        return ev
    if byz_keys:
        raise ValueError(f"{where}: {byz_keys} only go with action byzantine")
    if action in ("kill", "pause", "restart") and ev.target is None:
        raise ValueError(f"{where}: {action} needs a target")
    if action == "partition":
        if ev.mode not in PARTITIONS:
            raise ValueError(f"{where}: mode must be one of {PARTITIONS}")
        if ev.target is None and (ev.src is None or ev.dst is None):
            raise ValueError(f"{where}: partition needs a target, or both src and dst")
    if action == "netem":
        if not ev.params:
            raise ValueError(f"{where}: netem needs params")
        r = Rule.from_dict(ev.params)
        if r.partition:
            raise ValueError(f"{where}: use action partition, not netem params.partition")
    return ev


def parse(d: dict) -> Scenario:
    if not isinstance(d, dict):
        raise ValueError("scenario must be a mapping")
    bad = set(d) - SCENARIO_KEYS
    if bad:
        raise ValueError(f"scenario: unknown keys {sorted(bad)}")
    events = [parse_event(e, i) for i, e in enumerate(d.get("timeline") or [])]
    if sum(e.action == "byzantine" for e in events) > 1:
        raise ValueError("scenario: at most one byzantine event (it becomes the run's attack config)")
    fps = list(d.get("failpoints") or [])
    for f in fps:
        if not isinstance(f, dict) or set(f) != {"round", "point"}:
            raise ValueError(f"scenario: failpoints entries are {{round, point}}, got {f!r}")
    return Scenario(name=str(d.get("name", "scenario")), seed=int(d.get("seed", 0)), events=events,
                    baseline=Rule.from_dict(d["baseline"]) if d.get("baseline") else None, failpoints=fps,
                    duration_s=None if d.get("duration_s") is None else float(d["duration_s"]),
                    description=str(d.get("description", "")))


def load(path: str | Path) -> Scenario:
    return parse(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


@dataclass(frozen=True, order=True)
class Firing:
    t: float                  # seconds after the engine's t0 (time-based) or the round number
    index: int
    k: int                    # firing number of this event


def schedule(sc: Scenario, horizon_s: float | None = None) -> list[Firing]:
    """Every time-based firing up to the horizon, sorted. Deterministic in sc.seed."""
    horizon = horizon_s if horizon_s is not None else (sc.duration_s or DEFAULT_HORIZON_S)
    out: list[Firing] = []
    for ev in sc.events:
        if ev.at is not None:
            j = rand(sc.seed, "jitter", ev.index, 0).uniform(-ev.jitter, ev.jitter) if ev.jitter else 0.0
            t = max(0.0, ev.at + j)
            if t <= horizon:
                out.append(Firing(t, ev.index, 0))
        elif ev.every is not None:
            end = min(horizon, ev.until if ev.until is not None else horizon)
            k = 0
            while ev.count is None or k < ev.count:
                base = ev.start + k * ev.every
                if base > end:
                    break
                j = rand(sc.seed, "jitter", ev.index, k).uniform(-ev.jitter, ev.jitter) if ev.jitter else 0.0
                t = max(ev.start, base + j)
                if t <= end:
                    out.append(Firing(t, ev.index, k))
                k += 1
    return sorted(out)


def compile_attack(sc: Scenario) -> dict | None:
    """The run config's `attack` section for the scenario's byzantine event (None: there is none).
    Keys are those of dfl.config DEFAULTS["attack"]; the planner passes it as an `attack=` override."""
    ev = next((e for e in sc.events if e.action == "byzantine"), None)
    if ev is None:
        return None
    out = {"name": ev.attack, "params": dict(ev.params), "start_round": int(ev.trigger_round)}
    if ev.clients is not None:
        out.update(clients=sorted(set(ev.clients)), fraction=0.0)
    else:
        out.update(clients=None, fraction=float(ev.fraction))
    return out


def phase_due(ev: Event, seen: set[tuple[int, str]], max_round: int | None) -> bool:
    """An at_phase trigger is due once the leader logged (round, phase), or a later round began."""
    if ev.at_phase is None:
        return False
    return ev.at_phase in seen or (max_round is not None and max_round > ev.at_phase[0])


def round_firings(sc: Scenario, prev_round: int, round_id: int) -> list[Firing]:
    """Round-based firings triggered when the open round moves from prev_round to round_id
    (prev_round < r <= round_id), in order."""
    out: list[Firing] = []
    for ev in sc.events:
        if ev.at_round is not None and prev_round < ev.at_round <= round_id:
            out.append(Firing(float(ev.at_round), ev.index, 0))
        elif ev.every_rounds is not None:
            for r in range(max(prev_round + 1, ev.start_round), round_id + 1):
                if (r - ev.start_round) % ev.every_rounds == 0:
                    k = (r - ev.start_round) // ev.every_rounds
                    if ev.count is None or k < ev.count:
                        out.append(Firing(float(r), ev.index, k))
    return sorted(out)
