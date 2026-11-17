"""In-process synchronous FedAvg: the reference implementation and the emulation harness.

Every client runs the same plugins the deployed client runs; only the transport
and the clock are simulated. Faults come from the `sim` config block:
slowdown factors make stragglers, dropout_prob drops clients for a round, and
`crash` kills a client from a given round onwards, `join` holds a client back until a given
round, and `exclude` keeps clients out entirely (unlearning by retraining, E12).

Uplink compression (`compress`, E13): each honest client's update, after the DP clip/noise
transforms, goes through dfl.plugins.compress before aggregation; error-feedback residuals persist per
client across rounds (`comp_state`). Only the uplink is compressed: the downlink model is dense. The
log gets bytes_up_compressed and cum_bytes_up_compressed. Attackers' updates are not compressed.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from dfl.common.hashing import tensor_hash
from dfl.common.seeds import derive_seed, rng, set_global_determinism, torch_gen
from dfl.common.serialize import load_vector
from dfl.core.round_policy import DeadlinePolicy, Outcome, cohort_size
from dfl.data.datasets import TensorDataset, load_dataset
from dfl.data.split import Split, client_id, split_for_run
from dfl.emulation.batched import BatchedTrainer
from dfl.interfaces import ClientInfo, RoundContext, Shard, Vector, WeightedInput
from dfl.plugins.aggregators import build_aggregator
from dfl.plugins.attacks import build_attack, malicious_indices, stamp_trigger
from dfl.plugins.compress import Compressor, build_compressor
from dfl.plugins.selectors import SELECTORS
from dfl.plugins.trainers.sgd import SGDTrainer
from dfl.plugins.transforms import Clip, StochasticQuantize, build_pipeline, dp_weight


@dataclass
class EmuClient:
    index: int
    client_id: str
    shard: Shard
    slowdown: float = 1.0
    crash_round: int | None = None
    known_dead: bool = False  # what the coordinator believes, learned from missed heartbeats
    join_round: int = 0
    excluded: bool = False

    def crashed_at(self, round_id: int) -> bool:
        return self.crash_round is not None and round_id >= self.crash_round

    def available(self, round_id: int) -> bool:
        return not self.known_dead and not self.excluded and round_id >= self.join_round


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
        self.split = split_for_run(cfg, self.ds.y_train.cpu().numpy())

        sim = cfg["sim"]
        slow = {int(k): float(v) for k, v in (sim.get("slowdown") or {}).items()}
        crash = {int(k): int(v) for k, v in (sim.get("crash") or {}).items()}
        join = {int(k): int(v) for k, v in (sim.get("join") or {}).items()}
        exclude = {int(i) for i in sim.get("exclude") or []}
        self.clients = []
        for i, ix in enumerate(self.split.indices):
            cid = client_id(i)
            t = torch.as_tensor(ix, device=self.device)
            shard = Shard(cid, self.ds.x_train[t], self.ds.y_train[t])
            self.clients.append(EmuClient(i, cid, shard, slow.get(i, 1.0), crash.get(i), join_round=join.get(i, 0),
                                          excluded=i in exclude))
        self.by_id = {c.client_id: c for c in self.clients}

        self.trainer = SGDTrainer(cfg["train"], self.ds.input_shape[0], self.ds.num_classes, self.device)
        # emulation.batched: train the cohort with one vmapped step per local step (WP7). Off keeps
        # the sequential trainer, so E0's bit-identical comparison with deployment is untouched.
        emu = cfg.get("emulation") or {}
        self.batched: BatchedTrainer | None = None
        if emu.get("batched", False):
            self.batched = BatchedTrainer.maybe(self.trainer, int(emu.get("chunk", 256)))
        self.aggregator = build_aggregator(cfg["aggregation"])
        self.selector = SELECTORS[cfg["round"]["selector"]]()
        self.policy = DeadlinePolicy(cfg["round"]["deadline"])
        # init.model_path: start from a saved flat model (e.g. a pretrained checkpoint) instead of the seeded init
        # (the seeded init still runs, so the global RNG state is the same either way).
        self.global_model = self.trainer.init_model(self.seed)
        init = (cfg.get("init") or {}).get("model_path")
        if init:
            loaded = load_vector(init, self.device).to(torch.float32).reshape(-1)
            if loaded.numel() != self.global_model.numel():
                raise ValueError(f"init.model_path {init}: {loaded.numel()} parameters, model "
                                 f"{cfg['train']['model']} has {self.global_model.numel()}")
            self.global_model = loaded
        self.n_params = self.global_model.numel()
        self.model_bytes = self.n_params * int(cfg["comm"]["bytes_per_param"])
        # Uplink compression; the downlink stays dense. comp_state[cid] holds a client's error-feedback
        # residual and generator across rounds.
        self.uplink: Compressor | None = None
        self.comp_state: dict[str, dict] = {}
        self.up_bytes = self.model_bytes  # one client's uplink message
        cc = cfg.get("compress") or {}
        if cc.get("kind", "none") != "none":
            if cfg["secagg"]["enabled"] or int(cfg["aggregation"]["group_size"]) > 1:
                raise ValueError("compress is incompatible with secagg and grouped aggregation (dense sums)")
            self.uplink = build_compressor(cc, self.seed)
            self.up_bytes = self.uplink.wire_bytes(self.n_params)
        self.cum_up_compressed = 0  # compressed uplink bytes so far
        self.cum_bytes_c = 0        # compressed uplink + dense downlink

        self.round_id = 0          # increments on every attempt, aborted ones included
        self.committed = 0
        self.sim_clock = 0.0
        self.cum_bytes = 0
        self.diverged = False
        self.stalled = False
        self.participants: set[str] = set()  # clients whose update entered a committed aggregate
        self.last_groups: list[list[str]] = []  # member ids of the last round's aggregation groups
        # Called after every commit with (round_id, model before the round, inputs); E12 stores
        # checkpoints and client updates through this.
        self.observers: list = []
        self._setup_adversary()
        dp = cfg["dp"]
        k = int(cfg["round"]["min_participants"])
        self.dp_cohort = cohort_size(cfg["round"], len(self.clients))
        self.pipeline = build_pipeline(dp, k, self.dp_cohort)
        self.sample_rate = self.dp_cohort / len(self.clients)

    # ------------------------------------------------------------------ WS3 setup
    def _setup_adversary(self) -> None:
        cfg = self.cfg
        n = len(self.clients)
        ac = cfg["attack"]
        # attack.clients (explicit indices) or round(fraction * N) seeded picks; the deployment uses the same set
        picks = malicious_indices(ac, n, self.seed)
        n_mal = len(picks)
        self.malicious = {client_id(int(i)) for i in picks}
        self.attack = build_attack(ac, n, n_mal, self.ds.num_classes) if n_mal else None
        self.attack_start = int(ac.get("start_round", 0))
        self.root = self._carve_root()
        self._setup_asr()

    def _carve_root(self) -> Shard | None:
        """FLTrust's small clean root dataset, held by the server (Cao et al. 2021 assume it exists).

        It is carved out of the *test* set, so it is disjoint from every client shard and the split
        digests are unchanged; the carved samples are removed from evaluation (self.ds.x_test)."""
        if self.cfg["aggregation"]["aggregator"] != "fltrust":
            return None
        size = int(self.cfg["aggregation"]["root_size"])
        n_test = len(self.ds.y_test)
        if not 0 < size < n_test:
            raise ValueError(f"aggregation.root_size must be in [1, {n_test - 1}], got {size}")
        idx = np.sort(rng(self.seed, "root").choice(n_test, size=size, replace=False))
        t = torch.as_tensor(idx, device=self.device)
        keep = torch.ones(n_test, dtype=torch.bool, device=self.device)
        keep[t] = False
        root = Shard("server", self.ds.x_test[t], self.ds.y_test[t])
        self.ds = dataclasses.replace(self.ds, x_test=self.ds.x_test[keep], y_test=self.ds.y_test[keep])
        return root

    def _setup_asr(self) -> None:
        # Backdoor success is measured on test images not already of the target class.
        self.asr_x = None
        if self.attack is not None and hasattr(self.attack, "target"):
            keep = self.ds.y_test != self.attack.target
            self.asr_x = stamp_trigger(self.ds.x_test[keep], self.attack.size, float(self.ds.x_train.max()))
            self.attack.trigger_value = float(self.ds.x_train.max())

    def _group(self, inputs: list[WeightedInput], r: int) -> list[WeightedInput]:
        """Reduce inputs to random group sums, as grouped SecAgg would (E6).

        Sets self.last_groups to each group's member ids (one group per input when ungrouped)."""
        g = int(self.cfg["aggregation"]["group_size"])
        if g <= 1:
            self.last_groups = [[i.source_id] for i in inputs]
            return inputs
        order = sorted(inputs, key=lambda i: i.source_id)
        perm = rng(self.seed, "groups", r).permutation(len(order))
        n_groups = max(1, len(order) // g)
        out, groups = [], []
        for j in range(n_groups):
            members = [order[p] for p in perm[j::n_groups]]
            vec = torch.stack([m.weighted() for m in members]).sum(dim=0)
            out.append(WeightedInput(f"g{j:03d}", vec, sum(m.weight for m in members), is_sum=True))
            groups.append([m.source_id for m in members])
        self.last_groups = groups
        return out

    def _train_clients(self, jobs: list[tuple[Shard, RoundContext]]) -> Iterator[tuple[Vector, int, float]]:
        """(delta, n_k, loss) per job from the global model, in order. Sequential: lazily, one client
        per item, exactly as before; batched: the whole list in one train_many call."""
        if self.batched is None or not jobs:
            for shard, ctx in jobs:
                yield self.trainer.train(self.global_model, shard, ctx)
            return
        deltas, ns, ls = self.batched.train_many(self.global_model, [j[0] for j in jobs], [j[1] for j in jobs])
        yield from zip(deltas.unbind(0), ns, ls, strict=True)

    def _client_input(self, cid: str, delta: torch.Tensor, n_k: int, ctx: RoundContext) -> WeightedInput:
        """The client's upload: the raw delta in plain mode, T(w * clip(delta)) in DP mode."""
        weighting = self.cfg["aggregation"]["weighting"]
        if self.pipeline is None:
            return WeightedInput(cid, delta, float(n_k) if weighting == "samples" else 1.0)
        w = dp_weight(n_k, self.cfg["dp"], weighting)
        return WeightedInput(cid, self.pipeline.run(delta, w, ctx), w, is_sum=True)

    def _compress(self, inp: WeightedInput) -> WeightedInput:
        """The client's message after uplink compression (what the server sees); identity when off."""
        if self.uplink is None:
            return inp
        st = self.comp_state.setdefault(inp.source_id, {"seed": derive_seed(self.seed, "compress", inp.source_id)})
        vec, _ = self.uplink(inp.vector, st)
        return WeightedInput(inp.source_id, vec, inp.weight, inp.is_sum)

    def _central_noise(self, agg: torch.Tensor, inputs: list[WeightedInput], r: int) -> torch.Tensor:
        """Central DP: the server adds N(0, sigma^2 C^2) to the weighted sum, i.e. divided by sum w."""
        dp = self.cfg["dp"]
        std = float(dp["sigma"]) * float(dp["clip"]) / sum(i.weight for i in inputs)
        g = torch_gen(self.seed, "dp_central", r, device=agg.device)
        return agg + std * torch.randn(agg.shape, generator=g, device=agg.device, dtype=agg.dtype)

    # ------------------------------------------------------------------ timing model
    def _client_time(self, c: EmuClient) -> float:
        tc = self.cfg["train"]
        sim = self.cfg["sim"]
        samples = len(c.shard) * int(tc["local_epochs"])
        if tc.get("max_local_steps"):
            samples = min(samples, int(tc["max_local_steps"]) * int(tc["batch_size"]))
        compute = samples / float(sim["samples_per_s"]) * c.slowdown
        comm = (self.model_bytes + self.up_bytes) / float(sim["bandwidth_Bps"]) + 2 * float(sim["latency_s"])
        return compute + comm

    # ------------------------------------------------------------------ one round
    def run_round(self) -> dict[str, Any]:
        cfg = self.cfg
        r = self.round_id
        self.round_id += 1
        k = int(cfg["round"]["min_participants"])

        infos = [ClientInfo(c.client_id, len(c.shard), alive=c.available(r)) for c in self.clients]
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
        up_c = self.up_bytes * len(uploaded)  # equals bytes_up without compression
        self.cum_up_compressed += up_c
        self.cum_bytes_c += bytes_down + up_c
        self.cum_bytes += bytes_down + bytes_up
        finite = [a for a in arrivals.values() if math.isfinite(a)]
        # The coordinator cannot know a missing client will never arrive, so a round closes early
        # only when the whole cohort is in; otherwise it lasts until the (possibly extended) deadline.
        # This matches deployment, where early_close fires only once every cohort member is accepted.
        if len(decision.accepted) == len(cohort) and decision.outcome is not Outcome.ABORT:
            round_time = max((arrivals[c] for c in decision.accepted), default=0.0)
        else:
            round_time = decision.deadline_s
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
        if self.uplink is not None:
            row["bytes_up_compressed"] = up_c
            row["cum_bytes_up_compressed"] = self.cum_up_compressed
            row["cum_bytes_compressed"] = self.cum_bytes_c
        self.policy.observe(finite)
        if decision.outcome is Outcome.ABORT:
            return row

        weighting = cfg["aggregation"]["weighting"]
        inputs, losses, norms = [], [], []
        attacking = self.attack is not None and r >= self.attack_start
        bad = [c for c in decision.accepted if attacking and c in self.malicious]
        honest_jobs = []  # late and dropped clients' work is discarded, so skip it
        for cid in decision.accepted:
            if cid in bad:
                continue
            c = self.by_id[cid]
            ctx = RoundContext(r, self.seed, self.global_model, cfg, client_id=cid,
                               n_samples=len(c.shard), min_participants=k)
            honest_jobs.append((cid, c.shard, ctx))
        trained = self._train_clients([(shard, ctx) for _, shard, ctx in honest_jobs])
        for (cid, _, ctx), (delta, n_k, loss) in zip(honest_jobs, trained, strict=True):
            norms.append(float(delta.norm()))
            inputs.append(self._compress(self._client_input(cid, delta, n_k, ctx)))
            losses.append(loss)
        row["update_norm_median"] = float(np.median(norms)) if norms else float("nan")
        if bad:  # attackers go last: the colluding ones read the honest updates' statistics
            honest = torch.stack([i.vector for i in inputs]) if inputs else None
            stats = {} if honest is None else {
                "benign_mean": honest.mean(dim=0), "benign_std": honest.std(dim=0, unbiased=False),
                "benign_norm_median": float(honest.norm(dim=1).median())}
            prepared = []
            for cid in bad:
                c = self.by_id[cid]
                ctx = RoundContext(r, self.seed, self.global_model, cfg, client_id=cid,
                                   n_samples=len(c.shard), min_participants=k, extra=dict(stats))
                prepared.append((cid, self.attack.poison_shard(c.shard, ctx), ctx))
            alie = self.attack.name == "alie"  # its update ignores local training
            trained = self._train_clients([] if alie else [(shard, ctx) for _, shard, ctx in prepared])
            for cid, shard, ctx in prepared:
                if alie:
                    delta, n_k, loss = torch.zeros_like(self.global_model), len(shard), float("nan")
                else:
                    delta, n_k, loss = next(trained)
                delta = self.attack.corrupt(delta, shard, ctx)
                w = float(n_k) if weighting == "samples" else 1.0
                inputs.append(WeightedInput(cid, delta, w))  # an attacker skips clipping and noise
        row["malicious"] = len(bad)

        agg_ctx = RoundContext(r, self.seed, self.global_model, cfg, min_participants=k)
        if self.root is not None:
            sctx = RoundContext(r, self.seed, self.global_model, cfg, client_id="server",
                                n_samples=len(self.root))
            agg_ctx.extra["server_update"] = self.trainer.train(self.global_model, self.root, sctx)[0]
        grouped = self._group(inputs, r)
        attackers = set(bad)  # E6: measured poisoned-group fraction vs the predicted 1-(1-f)^g
        row["groups"] = len(self.last_groups)
        row["poisoned_groups"] = sum(any(m in attackers for m in grp) for grp in self.last_groups)
        if not all(torch.isfinite(i.vector).all() for i in grouped):
            self.diverged = True  # e.g. undefended FedAvg under a sign-flip attack: that is a result
            row["outcome"] = "diverged"
            return row
        try:
            agg = self.aggregator.aggregate(grouped, agg_ctx)
        except OverflowError:
            self.diverged = True
            row["outcome"] = "diverged"
            return row
        if "krum_guarantee" in agg_ctx.extra:  # F1: False when m <= 2f + 2, the Byzantine bound does not hold
            row["krum_guarantee"] = bool(agg_ctx.extra["krum_guarantee"])
            row["krum_f"] = int(agg_ctx.extra["krum_f"])
        if cfg["dp"]["mode"] == "central" and float(cfg["dp"]["sigma"]) > 0:
            agg = self._central_noise(agg, grouped, r)
        new_model = self.global_model + float(cfg["aggregation"]["server_lr"]) * agg
        if not torch.isfinite(new_model).all():
            self.diverged = True
            row["outcome"] = "diverged"
            return row
        for obs in self.observers:
            obs(r, self.global_model, inputs)
        self.global_model = new_model
        self.committed += 1
        self.participants.update(i.source_id for i in inputs)
        row["committed_round"] = self.committed
        if self.pipeline is not None:
            clip = self.pipeline.get(Clip)
            row["clipped_frac"] = clip.clipped / max(clip.seen, 1)
            clip.clipped = clip.seen = 0
            quant = self.pipeline.get(StochasticQuantize)
            if quant is not None:
                row["saturated"], quant.saturated = quant.saturated, 0
        row["train_loss"] = float(np.mean(losses)) if losses else float("nan")
        row["model_sha256"] = tensor_hash(self.global_model)
        if self.committed % int(cfg["eval"]["every"]) == 0 or self.committed == int(cfg["rounds"]):
            m = self.trainer.evaluate(self.global_model, self.ds.x_test, self.ds.y_test)
            row["test_loss"], row["test_acc"] = m["loss"], m["accuracy"]
            if self.asr_x is not None:  # attack success rate: triggered inputs sent to the target
                target = torch.full((len(self.asr_x),), self.attack.target, device=self.device)
                row["asr"] = self.trainer.evaluate(self.global_model, self.asr_x, target)["accuracy"]
        return row

    def run(self, log=None, max_attempts_factor: int = 4) -> torch.Tensor:
        target = int(self.cfg["rounds"])
        attempts = 0
        while self.committed < target:
            attempts += 1
            if attempts > max_attempts_factor * target:
                # Fewer than K clients can make the deadline, so every round aborts and reopens:
                # the system is safe but cannot progress. That is a result (liveness lost), not a crash.
                self.stalled = True
                break
            row = self.run_round()
            if log:
                log(row)
            if self.diverged:  # the model blew up; later rounds would only repeat that
                break
        return self.global_model

    def split_manifest(self) -> dict[str, Any]:
        return self.split.manifest(self.ds.y_train.cpu().numpy(), self.ds.num_classes)
