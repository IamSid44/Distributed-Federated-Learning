"""In-process synchronous FedAvg: the reference implementation and the emulation harness.

Every client runs the same plugins the deployed client runs; only the transport
and the clock are simulated. Faults come from the `sim` config block:
slowdown factors make stragglers, dropout_prob drops clients for a round, and
`crash` kills a client from a given round onwards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from dfl.common.hashing import tensor_hash
from dfl.common.seeds import rng, set_global_determinism
from dfl.core.round_policy import DeadlinePolicy, Outcome, cohort_size
from dfl.data.datasets import TensorDataset, load_dataset
from dfl.data.split import Split, make_split
from dfl.interfaces import ClientInfo, RoundContext, Shard, WeightedInput
from dfl.plugins.aggregators import build_aggregator
from dfl.plugins.selectors import SELECTORS
from dfl.plugins.trainers.sgd import SGDTrainer


@dataclass
class EmuClient:
    index: int
    client_id: str
    shard: Shard
    slowdown: float = 1.0
    crash_round: int | None = None
    known_dead: bool = False  # what the coordinator believes, learned from missed heartbeats

    def crashed_at(self, round_id: int) -> bool:
        return self.crash_round is not None and round_id >= self.crash_round


@dataclass
class Federation:
    cfg: dict[str, Any]
    ds: TensorDataset = field(init=False)
    split: Split = field(init=False)
    clients: list[EmuClient] = field(init=False)
    trainer: SGDTrainer = field(init=False)
    global_model: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        cfg = self.cfg
        self.seed = int(cfg["seed"])
        set_global_determinism(self.seed)
        device = cfg["device"] if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.ds = load_dataset(cfg["dataset"]["name"]).to(self.device)
        labels = self.ds.y_train.cpu().numpy()
        n = int(cfg["clients"]["n"])
        self.split = make_split(cfg["split"], labels, n, rng(self.seed, "split"))

        sim = cfg["sim"]
        slow = {int(k): float(v) for k, v in (sim.get("slowdown") or {}).items()}
        crash = {int(k): int(v) for k, v in (sim.get("crash") or {}).items()}
        self.clients = []
        for i, ix in enumerate(self.split.indices):
            cid = f"c{i:03d}"
            t = torch.as_tensor(ix, device=self.device)
            shard = Shard(cid, self.ds.x_train[t], self.ds.y_train[t])
            self.clients.append(EmuClient(i, cid, shard, slow.get(i, 1.0), crash.get(i)))
        self.by_id = {c.client_id: c for c in self.clients}

        self.trainer = SGDTrainer(cfg["train"], self.ds.input_shape[0], self.ds.num_classes, self.device)
        self.aggregator = build_aggregator(cfg["aggregation"])
        self.selector = SELECTORS[cfg["round"]["selector"]]()
        self.policy = DeadlinePolicy(cfg["round"]["deadline"])
        self.global_model = self.trainer.init_model(self.seed)
        self.n_params = self.global_model.numel()
        self.model_bytes = self.n_params * int(cfg["comm"]["bytes_per_param"])

        self.round_id = 0          # increments on every attempt, aborted ones included
        self.committed = 0
        self.sim_clock = 0.0
        self.cum_bytes = 0

    # ------------------------------------------------------------------ timing model
    def _client_time(self, c: EmuClient) -> float:
        tc = self.cfg["train"]
        sim = self.cfg["sim"]
        samples = len(c.shard) * int(tc["local_epochs"])
        if tc.get("max_local_steps"):
            samples = min(samples, int(tc["max_local_steps"]) * int(tc["batch_size"]))
        compute = samples / float(sim["samples_per_s"]) * c.slowdown
        comm = 2 * self.model_bytes / float(sim["bandwidth_Bps"]) + 2 * float(sim["latency_s"])
        return compute + comm

    # ------------------------------------------------------------------ one round
    def run_round(self) -> dict[str, Any]:
        cfg = self.cfg
        r = self.round_id
        self.round_id += 1
        k = int(cfg["round"]["min_participants"])

        infos = [ClientInfo(c.client_id, len(c.shard), alive=not c.known_dead) for c in self.clients]
        size = cohort_size(cfg["round"], sum(i.alive for i in infos))
        cohort = self.selector.select(infos, size, rng(self.seed, "select", r))

        drop_rng = rng(self.seed, "dropout", r)
        p_drop = float(cfg["sim"]["dropout_prob"])
        arrivals: dict[str, float] = {}
        dropped: list[str] = []
        for cid in cohort:
            c = self.by_id[cid]
            if c.crashed_at(r):
                arrivals[cid] = math.inf
                c.known_dead = True  # misses heartbeats from here on
                dropped.append(cid)
            elif drop_rng.random() < p_drop:
                arrivals[cid] = math.inf
                dropped.append(cid)
            else:
                arrivals[cid] = self._client_time(c)

        decision = self.policy.decide(arrivals, k)
        uploaded = [c for c in cohort if math.isfinite(arrivals[c])]
        bytes_down = self.model_bytes * len(cohort)
        bytes_up = self.model_bytes * len(uploaded)
        self.cum_bytes += bytes_down + bytes_up
        finite = [a for a in arrivals.values() if math.isfinite(a)]
        round_time = decision.deadline_s if decision.outcome is Outcome.ABORT else min(
            decision.deadline_s, max((arrivals[c] for c in decision.accepted), default=0.0)
        )
        self.sim_clock += round_time

        row: dict[str, Any] = {
            "round_id": r,
            "outcome": decision.outcome.value,
            "cohort": len(cohort),
            "accepted": len(decision.accepted),
            "late": len(decision.late),
            "dropped": len(dropped),
            "deadline_s": decision.deadline_s,
            "extended": decision.extended,
            "round_time_s": round_time,
            "sim_clock_s": self.sim_clock,
            "bytes_down": bytes_down,
            "bytes_up": bytes_up,
            "cum_bytes": self.cum_bytes,
            "discarded_samples": sum(
                len(self.by_id[c].shard) * int(cfg["train"]["local_epochs"]) for c in decision.late
            ),
        }
        self.policy.observe(finite)
        if decision.outcome is Outcome.ABORT:
            return row

        weighting = cfg["aggregation"]["weighting"]
        inputs, losses = [], []
        for cid in decision.accepted:  # late and dropped clients' work is discarded, so skip it
            c = self.by_id[cid]
            ctx = RoundContext(r, self.seed, self.global_model, cfg, client_id=cid,
                               n_samples=len(c.shard), min_participants=k)
            delta, n_k, loss = self.trainer.train(self.global_model, c.shard, ctx)
            w = float(n_k) if weighting == "samples" else 1.0
            inputs.append(WeightedInput(cid, delta, w))
            losses.append(loss)

        agg_ctx = RoundContext(r, self.seed, self.global_model, cfg, min_participants=k)
        agg = self.aggregator.aggregate(inputs, agg_ctx)
        self.global_model = self.global_model + float(cfg["aggregation"]["server_lr"]) * agg
        self.committed += 1
        row["committed_round"] = self.committed
        row["train_loss"] = float(np.mean(losses))
        row["model_sha256"] = tensor_hash(self.global_model)
        if self.committed % int(cfg["eval"]["every"]) == 0 or self.committed == int(cfg["rounds"]):
            m = self.trainer.evaluate(self.global_model, self.ds.x_test, self.ds.y_test)
            row["test_loss"], row["test_acc"] = m["loss"], m["accuracy"]
        return row

    def run(self, log=None, max_attempts_factor: int = 4) -> torch.Tensor:
        target = int(self.cfg["rounds"])
        attempts = 0
        while self.committed < target:
            attempts += 1
            if attempts > max_attempts_factor * target:
                raise RuntimeError(f"gave up: {attempts} attempts for {self.committed} committed rounds")
            row = self.run_round()
            if log:
                log(row)
        return self.global_model

    def split_manifest(self) -> dict[str, Any]:
        return self.split.manifest(self.ds.y_train.cpu().numpy(), self.ds.num_classes)
