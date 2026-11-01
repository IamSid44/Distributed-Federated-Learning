"""Asynchronous buffered FL, FedBuff (Nguyen et al. 2022), on the emulator's simulated clock (E11).

`concurrency` clients train at once, each on whatever model version is current when it starts.
Finished updates go into a buffer; once `buffer` have arrived the server applies

    w <- w + server_lr * (1 / buffer) * sum_i s(tau_i) * delta_i,    s(tau) = 1 / sqrt(1 + tau)

where tau_i is the update's staleness: how many server steps happened while it trained. The
finished client goes back to the idle pool and a new client (uniform over idle ones) starts at
once, so no one waits for stragglers. Plain mode only: SecAgg needs a synchronous cohort.

Same clients, data, trainer and timing model as the synchronous Federation, so time-to-accuracy
is comparable. `rounds` counts server steps.
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np
import torch

from dfl.common.hashing import tensor_hash
from dfl.common.seeds import rng
from dfl.emulation.sync import Federation
from dfl.interfaces import RoundContext


class FedBuff(Federation):
    def run(self, log=None, max_attempts_factor: int = 4) -> torch.Tensor:
        cfg = self.cfg
        a = cfg["async"]
        conc, buf_size = int(a["concurrency"]), int(a["buffer"])
        lr_s = float(cfg["aggregation"]["server_lr"])
        target = int(cfg["rounds"])
        version, clock, jobs = 0, 0.0, 0
        idle = sorted(c.client_id for c in self.clients if c.available(0))
        running: list[tuple[float, int, str, int, torch.Tensor, float]] = []
        buffer: list[tuple[str, torch.Tensor, int]] = []
        staleness_all: list[int] = []

        def start(now: float) -> None:
            nonlocal jobs
            pick = rng(self.seed, "async_pick", jobs).integers(len(idle))
            cid = idle.pop(int(pick))
            c = self.by_id[cid]
            # the job id plays the role of the round id for this client's batch order
            ctx = RoundContext(jobs, self.seed, self.global_model, cfg, client_id=cid, n_samples=len(c.shard))
            delta, _, loss = self.trainer.train(self.global_model, c.shard, ctx)
            heapq.heappush(running, (now + self._client_time(c), jobs, cid, version, delta, loss))
            self.cum_bytes += 2 * self.model_bytes
            jobs += 1

        for _ in range(min(conc, len(idle))):
            start(0.0)
        losses: list[float] = []
        while version < target and running:
            clock, _, cid, v0, delta, loss = heapq.heappop(running)
            idle.append(cid)
            idle.sort()
            tau = version - v0
            staleness_all.append(tau)
            buffer.append((cid, delta, tau))
            losses.append(loss)
            if len(buffer) == buf_size:
                total = torch.zeros_like(self.global_model, dtype=torch.float64)
                for _, d, t in sorted(buffer, key=lambda b: b[0]):  # fixed order: deterministic sum
                    total += d.double() / float(np.sqrt(1.0 + t))
                new_model = self.global_model + (lr_s * total / buf_size).float()
                taus = [t for _, _, t in buffer]
                self.participants.update(b[0] for b in buffer)
                buffer.clear()
                if not torch.isfinite(new_model).all():
                    self.diverged = True
                    break
                self.global_model = new_model
                version += 1
                self.committed = self.round_id = version
                row: dict[str, Any] = {
                    "round_id": version - 1, "outcome": "commit", "committed_round": version,
                    "sim_clock_s": clock, "cum_bytes": self.cum_bytes, "accepted": buf_size, "cohort": buf_size,
                    "late": 0, "train_loss": float(np.mean(losses)), "staleness_mean": float(np.mean(taus)),
                    "staleness_max": int(max(taus)), "staleness": taus, "client_jobs": jobs,
                    "model_sha256": tensor_hash(self.global_model)}
                losses.clear()
                if version % int(cfg["eval"]["every"]) == 0 or version == target:
                    m = self.trainer.evaluate(self.global_model, self.ds.x_test, self.ds.y_test)
                    row["test_loss"], row["test_acc"] = m["loss"], m["accuracy"]
                if log:
                    log(row)
            start(clock)
        self.sim_clock = clock
        self.staleness_hist = np.bincount(staleness_all).tolist() if staleness_all else []
        return self.global_model
