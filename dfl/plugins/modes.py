"""Execution modes and the compatibility rules `config.validate` enforces.

Two modes drive the six plugin interfaces: in-process emulation (dfl.emulation) and gRPC deployment
(dfl.client / dfl.coordinator). Gossip (dfl.gossip) and FedLoRA (dfl.fedlora) are separate runners
with their own loops and are not Modes; they reuse the emulator's pieces and are listed in RUNNERS.

Each Mode declares which client-pipeline transforms it composes with (`compatible_transforms`, names
as in dfl.plugins.transforms plus "mask" for SecAgg masking) and which aggregators it can run.
`transforms_required(cfg)` derives the transforms a config needs, and `check_config(cfg)` raises
ValueError when no mode can run the config or when a rule below is broken:

  F2  an aggregator with needs_individual_updates (median, trimmed mean, Krum, norm clipping, FLTrust)
      must see individual updates or at least several group sums. With secagg.enabled and
      secagg.group_size = 0 (one group for the whole cohort) or a group as large as the cohort, the
      server only ever sees one sum, so the robust rule would be a no-op: rejected. Set
      secagg.group_size so that the cohort splits into >= 2 groups (the E6 setting); the rule then
      runs across group means.
  async (FedBuff) has no synchronous cohort, which SecAgg masks and grouped sums need: rejected.
      Nor can distributed DP size its per-client noise share without a fixed cohort: central DP only.
  compression after distributed DP noise is not supported (the noise shares assume dense, exact
      sums): use central DP. (compress + secagg is rejected in config._validate_extensions.)
"""

from __future__ import annotations

from typing import Any, ClassVar

from dfl.interfaces import Mode, RoundContext, RoundResult

# Client-pipeline transform names (dfl.plugins.transforms), plus SecAgg masking.
ALL_TRANSFORMS = frozenset({"clip", "dp_noise", "quantize", "mask"})
RUNNERS = {"gossip": "dfl.gossip.run", "fedlora": "dfl.fedlora.run"}  # not Modes: their own round loops


class EmulationMode(Mode):
    """Everything runs in one process on a simulated clock (dfl.emulation.sync.Federation).

    Grouped SecAgg is emulated by summing random groups (aggregation.group_size), so no real masking
    transform exists here: the group sum is what masking would reveal."""

    name: ClassVar[str] = "emulation"
    compatible_transforms: ClassVar[frozenset[str]] = frozenset({"clip", "dp_noise", "quantize"})
    compatible_aggregators: ClassVar[frozenset[str] | None] = None  # all of them

    def __init__(self, federation: Any = None):
        self.federation = federation

    def run_round(self, ctx: RoundContext) -> RoundResult:
        if self.federation is None:
            raise RuntimeError("EmulationMode needs a Federation (EmulationMode(federation))")
        fed = self.federation
        row = fed.run_round()
        committed = "committed_round" in row
        metrics = {k: float(v) for k, v in row.items() if isinstance(v, int | float) and not isinstance(v, bool)}
        return RoundResult(round_id=int(row["round_id"]), new_model=fed.global_model,
                           accepted=[] if not committed else sorted(fed.participants),
                           rejected={}, metrics=metrics, committed=committed)


class DeploymentMode(Mode):
    """Real processes over gRPC with Raft-replicated coordinators; SecAgg masks are real.

    Rounds are driven by the coordinator state machine, not by a caller, so run_round is not offered.
    FLTrust needs a server-held root update the coordinator does not compute, so it is emulation-only."""

    name: ClassVar[str] = "deployment"
    compatible_transforms: ClassVar[frozenset[str]] = ALL_TRANSFORMS
    compatible_aggregators: ClassVar[frozenset[str] | None] = frozenset(
        {"fedavg", "fedprox", "median", "trimmed_mean", "krum", "multikrum", "normclip"})

    def run_round(self, ctx: RoundContext) -> RoundResult:
        raise NotImplementedError("deployment rounds are driven by dfl.coordinator.server, not by run_round")


MODES: dict[str, type[Mode]] = {EmulationMode.name: EmulationMode, DeploymentMode.name: DeploymentMode}


def transforms_required(cfg: dict[str, Any]) -> set[str]:
    """Client-pipeline transforms the config switches on."""
    need: set[str] = set()
    dp = cfg["dp"]["mode"]
    if dp != "off":
        need.add("clip")
    if dp == "distributed":
        need |= {"dp_noise", "quantize"}
    if cfg["secagg"]["enabled"]:
        need |= {"quantize", "mask"}
    return need


def effective_groups(cfg: dict[str, Any]) -> int:
    """How many SecAgg groups the cohort splits into (1: the server only sees one sum)."""
    g = int(cfg["secagg"]["group_size"])
    cohort = cfg["round"]["cohort_size"] or cfg["clients"]["n"]
    cohort = int(cohort)
    return 1 if g <= 0 or g >= cohort else max(1, cohort // g)


def modes_for(cfg: dict[str, Any]) -> list[str]:
    """Names of the modes that can run this config's transforms and aggregator."""
    need = transforms_required(cfg)
    agg = cfg["aggregation"]["aggregator"]
    out = []
    for name, mode in MODES.items():
        if not need <= mode.compatible_transforms:
            continue
        allowed = getattr(mode, "compatible_aggregators", None)
        if allowed is not None and agg not in allowed:
            continue
        out.append(name)
    return out


def check_config(cfg: dict[str, Any]) -> None:
    """Raise ValueError for a config no mode can run, or one that breaks the F2 / FedBuff rules."""
    from dfl.plugins.aggregators import AGGREGATORS

    agg = cfg["aggregation"]["aggregator"]
    if agg not in AGGREGATORS:
        raise ValueError(f"unknown aggregator {agg!r}; known: {sorted(AGGREGATORS)}")
    secagg = bool(cfg["secagg"]["enabled"])
    if AGGREGATORS[agg].needs_individual_updates and secagg and effective_groups(cfg) < 2:
        raise ValueError(
            f"aggregator {agg!r} needs individual updates, but secagg hides them inside one group; "
            f"set secagg.group_size so the cohort splits into >= 2 groups (robust rule across group sums)")
    if cfg["async"]["enabled"]:
        if secagg:
            raise ValueError("async (FedBuff) is incompatible with secagg: masks need a synchronous cohort")
        if int(cfg["aggregation"]["group_size"]) > 1:
            raise ValueError("async (FedBuff) is incompatible with aggregation.group_size > 1")
        if cfg["dp"]["mode"] == "distributed":
            raise ValueError("async (FedBuff) supports central DP only (no fixed cohort to size the noise for)")
    if cfg["compress"]["kind"] != "none" and cfg["dp"]["mode"] == "distributed":
        raise ValueError("compression after distributed DP noise is not supported; use central DP")
    if not modes_for(cfg):
        raise ValueError(
            f"no execution mode can run aggregator {agg!r} with transforms {sorted(transforms_required(cfg))}")
