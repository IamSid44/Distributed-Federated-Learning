"""Asynchronous buffered FL, FedBuff (Nguyen et al. 2022), on the emulator's simulated clock (E11).

`concurrency` clients train at once, each on whatever model version is current when it starts.
Finished updates go into a buffer; once `buffer` have arrived the server applies

    w <- w + server_lr * Aggregator({ s(tau_i) * u_i , weight_i })

where u_i is the client's upload exactly as the synchronous Federation builds it (the raw delta, or
T(w * clip(delta)) in DP mode, then uplink compression), weight_i its aggregation weight (n_k for
`aggregation.weighting: samples`, 1 for uniform, the capped weight under DP), tau_i the update's
staleness (server steps that happened while it trained) and s(tau) = (1 + tau)^-a with
a = async.staleness_exponent (0.5 is the FedBuff paper's 1/sqrt(1 + tau), 0 disables the discount).
The configured aggregator (fedavg / fedprox, the only ones validate() allows with async) averages the
discounted updates, so with a = 0 and equal staleness a FedBuff step is the same FedAvg step as a
synchronous round over the same clients. Central DP noise is added to the buffer's sum exactly as in
the synchronous round.

Like-for-like with the synchronous Federation (same clients, data, trainer, timing model):
  * sim.slowdown sets each client's job time; sim.dropout_prob loses a job (the client is back in the
    idle pool, its update is discarded, bytes up are not counted); sim.crash {client: version} kills a
    client from that server version on: a job finishing after that is lost and the client is never
    picked again.
  * dp.mode (clip / central / distributed) and compress.* apply to every upload as in sync.
  * metrics rows carry the sync fields (cohort, accepted, late, dropped, round_time_s, bytes_down,
    bytes_up, cum_bytes, update_norm_median, clipped_frac, train_loss, test_acc, model_sha256) plus the
    staleness of the buffered updates. `rounds` counts server steps; time-to-accuracy is read off
    sim_clock_s.
Plain mode only: SecAgg masks need a synchronous cohort, and attackers are not modelled.
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np
import torch

from dfl.common.hashing import tensor_hash
from dfl.common.seeds import rng
from dfl.emulation.sync import Federation
from dfl.interfaces import RoundContext, WeightedInput
from dfl.plugins.transforms import Clip


def staleness_discount(tau: int | float, exponent: float) -> float:
    """s(tau) = (1 + tau)^-exponent."""
    return float((1.0 + float(tau)) ** (-float(exponent)))


class FedBuff(Federation):
    def __post_init__(self) -> None:
        super().__post_init__()
        if self.attack is not None:
            raise ValueError("FedBuff does not model Byzantine clients: set attack.fraction=0")

    def run(self, log=None, max_attempts_factor: int = 4) -> torch.Tensor:
        cfg = self.cfg
        a = cfg["async"]
        conc, buf_size = int(a["concurrency"]), int(a["buffer"])
        exponent = float(a["staleness_exponent"])
        lr_s = float(cfg["aggregation"]["server_lr"])
        p_drop = float(cfg["sim"]["dropout_prob"])
        k = int(cfg["round"]["min_participants"])
        target = int(cfg["rounds"])
        version, clock, jobs = 0, 0.0, 0
        idle = sorted(c.client_id for c in self.clients if c.available(0))
        # (finish time, job id, client, start version, upload or None if lost, train loss, delta norm)
        running: list[tuple[float, int, str, int, WeightedInput | None, float, float]] = []
        buffer: list[tuple[WeightedInput, int]] = []
        staleness_all: list[int] = []
        step = {"down": 0, "up": 0, "up_c": 0, "dropped": 0, "lost_crash": 0, "norms": [], "losses": []}

        def start(now: float) -> None:
            nonlocal jobs
            while idle:
                pick = rng(self.seed, "async_pick", jobs).integers(len(idle))
                cid = idle.pop(int(pick))
                c = self.by_id[cid]
                if c.crashed_at(version):  # the coordinator learns of it from missed heartbeats
                    c.known_dead = True
                    jobs += 1
                    continue
                break
            else:
                return
            self.cum_bytes += self.model_bytes
            step["down"] += self.model_bytes
            lost = bool(rng(self.seed, "async_dropout", jobs).random() < p_drop)
            upload, loss, norm = None, float("nan"), float("nan")
            if not lost:  # a job that will be lost is never trained: skip the work
                # the job id plays the role of the round id for this client's batch order
                ctx = RoundContext(jobs, self.seed, self.global_model, cfg, client_id=cid,
                                   n_samples=len(c.shard), min_participants=k)
                delta, n_k, loss = self.trainer.train(self.global_model, c.shard, ctx)
                norm = float(delta.norm())
                upload = self._compress(self._client_input(cid, delta, n_k, ctx))
            heapq.heappush(running, (now + self._client_time(c), jobs, cid, version, upload, loss, norm))
            jobs += 1

        for _ in range(min(conc, len(idle))):
            start(0.0)
        t_last = 0.0
        while version < target and running:
            clock, _, cid, v0, upload, loss, norm = heapq.heappop(running)
            c = self.by_id[cid]
            idle.append(cid)
            idle.sort()
            if upload is not None and c.crashed_at(version):  # died while training
                upload = None
                step["lost_crash"] += 1
            if c.crashed_at(version):
                c.known_dead = True
                idle.remove(cid)
            if upload is None:
                step["dropped"] += 1
                start(clock)
                continue
            tau = version - v0
            staleness_all.append(tau)
            step["up"] += self.model_bytes
            step["up_c"] += self.up_bytes
            self.cum_bytes += self.model_bytes
            self.cum_up_compressed += self.up_bytes
            self.cum_bytes_c += self.model_bytes + self.up_bytes  # dense downlink + compressed uplink
            step["norms"].append(norm)
            step["losses"].append(loss)
            buffer.append((upload, tau))
            if len(buffer) == buf_size:
                scaled = [WeightedInput(u.source_id, u.vector * staleness_discount(t, exponent), u.weight, u.is_sum)
                          for u, t in buffer]
                taus = [t for _, t in buffer]
                buffer.clear()
                agg_ctx = RoundContext(version, self.seed, self.global_model, cfg, min_participants=k)
                agg = self.aggregator.aggregate(scaled, agg_ctx)
                if cfg["dp"]["mode"] == "central" and float(cfg["dp"]["sigma"]) > 0:
                    agg = self._central_noise(agg, scaled, version)
                new_model = self.global_model + lr_s * agg
                if not torch.isfinite(new_model).all():
                    self.diverged = True
                    break
                self.global_model = new_model
                self.participants.update(u.source_id for u in scaled)
                version += 1
                self.committed = self.round_id = version
                row: dict[str, Any] = {
                    "round_id": version - 1, "outcome": "commit", "committed_round": version,
                    "sim_clock_s": clock, "round_time_s": clock - t_last, "cum_bytes": self.cum_bytes,
                    "accepted": buf_size, "cohort": buf_size + step["dropped"], "late": 0,
                    "dropped": step["dropped"], "lost_to_crash": step["lost_crash"], "malicious": 0,
                    "bytes_down": step["down"], "bytes_up": step["up"],
                    "update_norm_median": float(np.median(step["norms"])),
                    "train_loss": float(np.mean(step["losses"])), "staleness_mean": float(np.mean(taus)),
                    "staleness_max": int(max(taus)), "staleness": taus, "client_jobs": jobs,
                    "model_sha256": tensor_hash(self.global_model)}
                if self.uplink is not None:
                    row["bytes_up_compressed"] = step["up_c"]
                    row["cum_bytes_up_compressed"] = self.cum_up_compressed
                    row["cum_bytes_compressed"] = self.cum_bytes_c
                if self.pipeline is not None:
                    clip = self.pipeline.get(Clip)
                    row["clipped_frac"] = clip.clipped / max(clip.seen, 1)
                    clip.clipped = clip.seen = 0
                t_last = clock
                step.update(down=0, up=0, up_c=0, dropped=0, lost_crash=0, norms=[], losses=[])
                if version % int(cfg["eval"]["every"]) == 0 or version == target:
                    m = self.trainer.evaluate(self.global_model, self.ds.x_test, self.ds.y_test)
                    row["test_loss"], row["test_acc"] = m["loss"], m["accuracy"]
                if log:
                    log(row)
            start(clock)
        self.stalled = version < target and not self.diverged  # every client crashed or the buffer cannot fill
        self.sim_clock = clock
        self.staleness_hist = np.bincount(staleness_all).tolist() if staleness_all else []
        return self.global_model
