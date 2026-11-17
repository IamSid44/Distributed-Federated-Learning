"""Decentralized SGD without a coordinator (E14), in emulation.

Every node holds its own model; the state is X in R^{N x P}, one row per node, all starting from
the same seeded init. Same clients, data split, trainer, seeds and timing model as the FedAvg
emulator (dfl.emulation.sync.Federation); the aggregator and selector are unused.

sync (D-PSGD, Lian et al. 2017), per step t:
    x_i <- x_i + local_update_i(x_i)          gossip.local_steps SGD steps from the node's own model
    X   <- W X                                Metropolis mixing over the alive neighbours
async (AD-PSGD, Lian et al. 2018), on the emulator's simulated clock: each node loops
    read x_i, compute a local update on it (takes the client's compute time),
    average pairwise with one random alive neighbour, x_i = x_j = (x_i + x_j) / 2,
    then add its update; the exchange takes the link time.
    `gossip.steps` then counts exchanges per node, so the work matches sync; a row is logged
    each time the cluster has done N more exchanges.

Compression (sync only): a compressor `compress(vec, state) -> (vec_hat, nbytes)` turns mixing into
CHOCO-gossip (Koloskova et al. 2019): each node keeps a public copy x_hat_i that its neighbours
also track; it sends q_i = C(x_i - x_hat_i), everyone sets x_hat_i += q_i, and
x_i <- x_i + gamma * sum_j W_ij (x_hat_j - x_hat_i). With the identity compressor and gamma = 1
that is exactly X <- W X.

Churn (gossip.churn): each step an alive node leaves with probability leave_rate and a departed one
rejoins with probability join_rate; explicit `events: [{step, leave: [i..]}, {step, join: [i..]}]`
and the emulator's sim.crash / sim.join also apply. Membership notices a departure after
`detect_steps` steps (0: at once, the ideal SWIM); until then exchanges with the departed node time
out and the weight stays on the sender; with `gossip.stale_mix: true` (sync only) the departed node
instead keeps its last model in its neighbours' averages, frozen, as if they reused the last message
they got from it (the deploy-mode branch's crash study; detect_steps 0 / ~3 / huge reproduces its
oracle / swim / none detectors). W is then rebuilt over the alive nodes (gossip.rewire:
the same topology kind over the survivors; false: the induced subgraph, which can disconnect).
A rejoining node pulls the model of a random neighbour in the new graph before training again.

Metrics per step: consensus distance (1/n) sum_i ||x_i - x_bar||^2 over the n alive nodes,
messages and bytes per node (cumulative, over all N slots), spectral gap of the current W, and,
every eval.every steps, the test accuracy of the mean model x_bar and of `eval_nodes` sampled nodes.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from dfl.common.hashing import tensor_hash
from dfl.common.seeds import rng
from dfl.emulation.sync import Federation
from dfl.gossip.topology import Topology, degrees, drop_unreachable, spectral_gap
from dfl.interfaces import RoundContext

Compressor = Callable[[torch.Tensor, dict], tuple[torch.Tensor, int]]

# Keys beyond config.DEFAULTS["gossip"]; read with these defaults.
EXTRA_DEFAULTS: dict[str, Any] = {
    "rewire": True,          # rebuild the topology over the survivors after churn
    "detect_steps": 0,       # steps before membership notices a departure
    "eval_nodes": 8,         # nodes whose own model is evaluated each eval step
    "compress_gamma": 1.0,   # CHOCO consensus step size when a compressor is set
    "stale_mix": False,      # sync: undetected departed nodes keep their frozen last model in the mix
}


def identity_compressor(vec: torch.Tensor, state: dict) -> tuple[torch.Tensor, int]:
    return vec, vec.numel() * 4


def choco_mix(X: torch.Tensor, X_hat: torch.Tensor, W: torch.Tensor, live, compress: Compressor,
              states: list[dict], gamma: float) -> tuple[torch.Tensor, int]:
    """One CHOCO-gossip step. Updates X_hat in place; returns (new X, largest message in bytes)."""
    sent = 0
    for i in live:
        q, nbytes = compress(X[i] - X_hat[i], states[i])
        X_hat[i] += q
        sent = max(sent, int(nbytes))
    return X + gamma * (W @ X_hat - X_hat), sent


def gossip_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    from dfl.config import deep_merge

    base = {"topology": "ring", "degree": 4, "mode": "sync", "steps": 200, "local_steps": 1,
            "churn": {"leave_rate": 0.0, "join_rate": 0.0, "min_alive": 2, "events": []}, **EXTRA_DEFAULTS}
    return deep_merge(base, cfg.get("gossip") or {})


class Gossip(Federation):
    """D-PSGD / AD-PSGD over the emulator's clients. `compressor` may be set before `run`."""

    compressor: Compressor | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        g = self.g = gossip_cfg(self.cfg)
        n = len(self.clients)
        self.n = n
        self.topo = Topology(g["topology"], n, int(g["degree"]), self.seed, bool(g["rewire"]))
        self.mode = g["mode"]
        self.steps = int(g["steps"])
        self.local_steps = int(g["local_steps"])
        bs = int(self.cfg["train"]["batch_size"])
        min_shard = min(len(c.shard) for c in self.clients)
        # local_steps mini-batches per exchange: cap the trainer's steps, with enough epochs to reach the cap
        self.trainer.cfg = {**self.trainer.cfg, "max_local_steps": self.local_steps,
                            "local_epochs": max(1, math.ceil(self.local_steps * bs / max(min_shard, 1)))}
        if getattr(self, "batched", None) is not None:
            self.batched.cfg = self.trainer.cfg
        self.X = self.global_model.unsqueeze(0).repeat(n, 1)
        self.alive = np.array([c.available(0) and not c.crashed_at(0) for c in self.clients])
        self.believed = self.alive.copy()        # what membership believes; lags departures by detect_steps
        self.detect_at: dict[int, int] = {}      # node -> step at which its departure is noticed
        self.excluded = np.array([c.excluded for c in self.clients])
        self.msgs = np.zeros(n, dtype=np.int64)
        self.bytes = np.zeros(n, dtype=np.int64)
        self.epoch = 0
        self.step = 0
        self.joins = self.leaves = 0
        self.cstate: list[dict] = [{} for _ in range(n)]
        self.X_hat: torch.Tensor | None = None
        self._rebuild()

    # ------------------------------------------------------------------ topology and churn
    def _rebuild(self) -> None:
        self.adj, w = self.topo.mixing(self.believed, self.epoch)
        self._w_believed = self.believed.copy()
        self.epoch += 1
        self.gap = spectral_gap(w, self.believed)
        self.W_np = w
        self._set_w()

    def _set_w(self) -> None:
        w = self.W_np
        down = self.believed & ~self.alive
        if down.any():
            if self.g["stale_mix"] and self.mode == "sync":
                w = w.copy()  # neighbours still mix the departed node's last model; its own row stays frozen
                w[down] = 0.0
                w[down, down] = 1.0
            else:
                w = drop_unreachable(w, down)
        self.W = torch.as_tensor(w, dtype=torch.float32, device=self.device)

    def _churn(self, step: int) -> bool:
        """Apply this step's departures and arrivals; True if membership changed."""
        ch = self.g["churn"]
        leave = set()
        join = set()
        for ev in ch.get("events") or []:
            if int(ev["step"]) == step:
                leave |= {int(i) for i in ev.get("leave", [])}
                join |= {int(i) for i in ev.get("join", [])}
        for c in self.clients:
            if c.crash_round == step:
                leave.add(c.index)
            if c.join_round == step and step > 0:
                join.add(c.index)
        r = rng(self.seed, "gossip_churn", step)
        p_leave, p_join = float(ch.get("leave_rate", 0.0)), float(ch.get("join_rate", 0.0))
        draws = r.random(self.n)
        for i in range(self.n):
            if self.excluded[i]:
                continue
            if self.alive[i] and p_leave > 0 and draws[i] < p_leave:
                leave.add(i)
            elif not self.alive[i] and p_join > 0 and draws[i] < p_join:
                join.add(i)
        min_alive = int(ch.get("min_alive", 2))
        changed = False
        for i in sorted(leave):
            if self.alive[i] and self.alive.sum() > min_alive:
                self.alive[i] = False
                self.leaves += 1
                self.detect_at[i] = step + int(self.g["detect_steps"])
                changed = True
        for i, at in list(self.detect_at.items()):
            if at <= step:
                del self.detect_at[i]
                if not self.alive[i]:
                    self.believed[i] = False
        rejoined = [i for i in sorted(join) if not self.alive[i] and not self.excluded[i]]
        for i in rejoined:
            self.alive[i] = self.believed[i] = True
            self.detect_at.pop(i, None)
            self.joins += 1
        if (self.believed != self._w_believed).any():
            self._rebuild()
        elif changed:
            self._set_w()  # departures not yet noticed: exchanges with them time out
        for i in rejoined:
            self._pull(i, r)
        return changed or bool(rejoined)

    def _pull(self, i: int, r: np.random.Generator) -> None:
        """A (re)joining node copies a random alive neighbour's model."""
        nbrs = [j for j in np.flatnonzero(self.adj[i]) if self.alive[j]]
        if not nbrs:
            return
        j = int(nbrs[int(r.integers(len(nbrs)))])
        self.X[i] = self.X[j]
        if self.X_hat is not None:
            self.X_hat[i] = self.X[i]
        self.msgs[j] += 1
        self.bytes[j] += self.model_bytes

    # ------------------------------------------------------------------ training
    def _train(self, nodes: list[int], round_id: int | list[int]) -> tuple[torch.Tensor, list[float]]:
        """Local updates (deltas [len(nodes), P]) of each node from its own current model."""
        rids = round_id if isinstance(round_id, list) else [round_id] * len(nodes)
        ctxs = [RoundContext(rid, self.seed, self.X[i], self.cfg, client_id=self.clients[i].client_id,
                             n_samples=len(self.clients[i].shard)) for i, rid in zip(nodes, rids, strict=True)]
        shards = [self.clients[i].shard for i in nodes]
        batched = getattr(self, "batched", None)
        if batched is not None and len(nodes) > 1:
            deltas, _, losses = batched.train_many(self.X[nodes], shards, ctxs)
            return deltas, losses
        out, losses = [], []
        for i, shard, ctx in zip(nodes, shards, ctxs, strict=True):
            delta, _, loss = self.trainer.train(self.X[i], shard, ctx)
            out.append(delta)
            losses.append(loss)
        return (torch.stack(out) if out else self.X[:0]), losses

    def _compute_time(self, i: int) -> float:
        c = self.clients[i]
        samples = min(len(c.shard), self.local_steps * int(self.cfg["train"]["batch_size"]))
        return samples / float(self.cfg["sim"]["samples_per_s"]) * c.slowdown

    def _link_time(self, nbytes: float, k: int = 1) -> float:
        sim = self.cfg["sim"]
        return k * nbytes / float(sim["bandwidth_Bps"]) + 2 * float(sim["latency_s"])

    # ------------------------------------------------------------------ sync D-PSGD
    def _mix(self) -> int:
        """One gossip round over W; returns bytes each node sends per neighbour."""
        if self.compressor is None:
            self.X = self.W @ self.X
            return self.model_bytes
        if self.X_hat is None:
            self.X_hat = self.global_model.unsqueeze(0).repeat(self.n, 1)
        self.X, sent = choco_mix(self.X, self.X_hat, self.W, np.flatnonzero(self.alive), self.compressor,
                                 self.cstate, float(self.g["compress_gamma"]))
        return sent

    def _sync_step(self, t: int) -> dict[str, Any]:
        live = [int(i) for i in np.flatnonzero(self.alive)]
        deltas, losses = self._train(live, t)
        if live:
            self.X[live] += deltas
        per_msg = self._mix()
        deg = degrees(self.adj, self.believed)
        for i in live:
            self.msgs[i] += int(deg[i])
            self.bytes[i] += int(deg[i]) * per_msg
        self.sim_clock += max((self._compute_time(i) + self._link_time(per_msg, int(deg[i])) for i in live),
                              default=0.0)
        return {"train_loss": float(np.mean(losses)) if losses else float("nan"), "bytes_per_msg": per_msg}

    # ------------------------------------------------------------------ metrics
    def _metrics(self, t: int, evaluate: bool) -> dict[str, Any]:
        live = np.flatnonzero(self.alive)
        xs = self.X[self._live()]
        xbar = xs.mean(dim=0)
        row: dict[str, Any] = {
            "round_id": t, "step": t + 1, "sim_clock_s": self.sim_clock, "alive": int(len(live)),
            "consensus": float(((xs - xbar) ** 2).sum(dim=1).mean()),
            "msgs_per_node": float(self.msgs.sum() / self.n), "bytes_per_node": float(self.bytes.sum() / self.n),
            "spectral_gap": self.gap, "degree_mean": float(degrees(self.adj, self.believed)[live].mean()),
            "joins": self.joins, "leaves": self.leaves,
        }
        row["cum_bytes"] = int(self.bytes.sum())
        if evaluate:
            m = self.trainer.evaluate(xbar, self.ds.x_test, self.ds.y_test)
            row["test_acc"], row["test_loss"] = m["accuracy"], m["loss"]
            k = min(int(self.g["eval_nodes"]), len(live))
            pick = np.sort(rng(self.seed, "eval_nodes", t).choice(live, size=k, replace=False))
            batched = getattr(self, "batched", None)
            if batched is not None:
                models = self.X[torch.as_tensor(pick, device=self.device)]
                accs = [r["accuracy"] for r in batched.evaluate_many(models, self.ds.x_test, self.ds.y_test)]
            else:
                accs = [self.trainer.evaluate(self.X[i], self.ds.x_test, self.ds.y_test)["accuracy"] for i in pick]
            row["node_acc_mean"] = float(np.mean(accs))
            row["node_acc_min"] = float(np.min(accs))
            row["node_acc_max"] = float(np.max(accs))
        return row

    def _live(self) -> torch.Tensor:
        return torch.as_tensor(np.flatnonzero(self.alive), device=self.device)

    def mean_model(self) -> torch.Tensor:
        return self.X[self._live()].mean(dim=0)

    def _eval_due(self, t: int) -> bool:
        return (t + 1) % int(self.cfg["eval"]["every"]) == 0 or t + 1 == self.steps

    # ------------------------------------------------------------------ drivers
    def run(self, log=None, max_attempts_factor: int = 4) -> torch.Tensor:
        if self.mode == "async":
            self._run_async(log)
        else:
            self._run_sync(log)
        self.global_model = self.mean_model()
        self.committed = self.step
        return self.global_model

    def _run_sync(self, log) -> None:
        for t in range(self.steps):
            if t > 0:
                self._churn(t)
            extra = self._sync_step(t)
            self.step = t + 1
            if not torch.isfinite(self.X[self._live()]).all():
                self.diverged = True
            row = {**self._metrics(t, self._eval_due(t) or self.diverged), **extra}
            if log:
                log(row)
            if self.diverged:
                break

    def _run_async(self, log) -> None:
        if self.compressor is not None:
            raise NotImplementedError("compression is implemented for sync gossip only (CHOCO)")
        heap: list[tuple[float, int, int, int, torch.Tensor, float]] = []
        life = np.zeros(self.n, dtype=np.int64)  # bumps on each leave, so in-flight work of a departed node is lost
        jobs = np.zeros(self.n, dtype=np.int64)  # per-node update counter (its batch-order round id)
        seq = 0

        def start(i: int, now: float) -> None:
            nonlocal seq
            d, losses = self._train([i], int(jobs[i]))
            jobs[i] += 1
            seq += 1
            heapq.heappush(heap, (now + self._compute_time(i), seq, i, int(life[i]), d[0], losses[0]))

        for i in np.flatnonzero(self.alive):
            start(int(i), 0.0)
        pick = rng(self.seed, "adpsgd")
        done, t, losses = 0, 0, []
        per_msg = self.model_bytes
        while t < self.steps and heap:
            now, _, i, lf, delta, loss = heapq.heappop(heap)
            if lf != life[i] or not self.alive[i]:
                continue
            self.sim_clock = now
            nbrs = [int(j) for j in np.flatnonzero(self.adj[i]) if self.believed[j]]
            j = nbrs[int(pick.integers(len(nbrs)))] if nbrs else None
            if j is not None and self.alive[j]:
                avg = (self.X[i] + self.X[j]) / 2
                self.X[i] = avg
                self.X[j] = avg
                self.msgs[[i, j]] += 1
                self.bytes[[i, j]] += per_msg
                link = self._link_time(per_msg)
            else:  # no neighbour, or it is down and not yet detected: the exchange times out
                if j is not None:
                    self.msgs[i] += 1
                link = self._link_time(0) + float(self.cfg["sim"]["latency_s"])
            self.X[i] += delta
            losses.append(loss)
            done += 1
            start(i, now + link)
            if done >= max(1, int(self.alive.sum())):
                done = 0
                if not torch.isfinite(self.X[self._live()]).all():
                    self.diverged = True
                row = {**self._metrics(t, self._eval_due(t) or self.diverged),
                       "train_loss": float(np.mean(losses)), "bytes_per_msg": per_msg}
                losses = []
                self.step = t = t + 1
                if log:
                    log(row)
                if self.diverged:
                    break
                before = self.alive.copy()
                self._churn(t)
                for k in np.flatnonzero(before & ~self.alive):
                    life[k] += 1
                for k in np.flatnonzero(~before & self.alive):
                    start(int(k), self.sim_clock)

    def summary(self) -> dict[str, Any]:
        xbar = self.mean_model()
        final = self.trainer.evaluate(xbar, self.ds.x_test, self.ds.y_test)
        return {"final_test_acc": final["accuracy"], "final_test_loss": final["loss"],
                "final_model_sha256": tensor_hash(xbar), "steps": self.step, "diverged": self.diverged,
                "sim_clock_s": self.sim_clock, "msgs_per_node": float(self.msgs.sum() / self.n),
                "bytes_per_node": float(self.bytes.sum() / self.n), "joins": self.joins, "leaves": self.leaves,
                "alive": int(self.alive.sum())}
