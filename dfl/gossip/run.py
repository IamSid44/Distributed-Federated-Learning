"""Gossip learning (WS6): D-PSGD (Lian et al. 2017) with SWIM membership, in emulation.

No server. Each round every live node trains locally from its own model, sends it to its graph
neighbours, and replaces its model with a Metropolis-weighted average of its own and the ones
it received. Who counts as a neighbour is the node's own membership view:

  detector=swim    SWIM failure detection (dfl.gossip.swim); a crashed neighbour keeps its last
                   (stale) model in the average until SWIM declares it dead
  detector=oracle  instant, perfect knowledge of who is alive (the reference)
  detector=none    nobody ever notices a crash: dead neighbours' stale models stay in the average

Per round: test accuracy of the average model, consensus distance (mean squared distance of the
nodes' models from their average), bytes sent. The graph's spectral gap is logged once.

    python -m dfl.gossip.run --config experiments/e14/base.yaml gossip.topology=ring
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np
import torch

from dfl.common.hashing import tensor_hash
from dfl.common.seeds import rng, set_global_determinism
from dfl.config import load_config
from dfl.data.datasets import load_dataset
from dfl.data.split import client_id, split_for_run
from dfl.gossip import graphs
from dfl.gossip.swim import Swim
from dfl.interfaces import RoundContext, Shard
from dfl.plugins.trainers.sgd import SGDTrainer
from dfl.runs import Run

DEFAULTS = {"topology": "torus", "degree": 4, "round_s": 2.0, "detector": "swim", "churn": {},
            "swim": {"period": 1.0, "timeout": 0.2, "k": 3, "loss": 0.0}}


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    g: dict[str, Any] = {**DEFAULTS, **(cfg.get("gossip") or {})}
    g["swim"] = {**DEFAULTS["swim"], **(g.get("swim") or {})}
    seed = int(cfg["seed"])
    set_global_determinism(seed)
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    ds = load_dataset(cfg["dataset"]["name"]).to(device)
    split = split_for_run(cfg, ds.y_train.cpu().numpy())
    n = split.n_clients
    shards = [Shard(client_id(i), ds.x_train[torch.as_tensor(ix, device=device)],
                    ds.y_train[torch.as_tensor(ix, device=device)]) for i, ix in enumerate(split.indices)]
    trainer = SGDTrainer(cfg["train"], ds.input_shape[0], ds.num_classes, device)
    x0 = trainer.init_model(seed)
    models = [x0.clone() for _ in range(n)]
    adj = graphs.build(g["topology"], n, rng(seed, "graph"), int(g["degree"]))
    gap = graphs.spectral_gap(graphs.metropolis(adj))
    model_bytes = x0.numel() * int(cfg["comm"]["bytes_per_param"])
    churn = {int(k): int(v) for k, v in (g["churn"] or {}).items()}  # node -> crash round
    swim = Swim(n, rng(seed, "swim"), period=float(g["swim"]["period"]), timeout=float(g["swim"]["timeout"]),
                k=int(g["swim"]["k"]), loss=float(g["swim"]["loss"]))
    alive = [True] * n
    last_seen: dict[tuple[int, int], tuple[torch.Tensor, int]] = {}  # (i, j) -> j's last model, degree

    run = Run(cfg)
    run.meta.update({"spectral_gap": gap, "topology": g["topology"], "detector": g["detector"],
                     "edges": int(adj.sum() // 2), "n_params": int(x0.numel())})
    cum_bytes = 0
    for r in range(int(cfg["rounds"])):
        for node, at in churn.items():
            if at == r and alive[node]:
                alive[node] = False
                swim.crash(node)
        swim.run_until((r + 1) * float(g["round_s"]))

        def believed(i: int) -> list[int]:
            nbrs = [int(j) for j in np.flatnonzero(adj[i])]
            if g["detector"] == "oracle":
                return [j for j in nbrs if alive[j]]
            if g["detector"] == "swim":
                view = swim.believed_alive(i)
                return [j for j in nbrs if j in view]
            return nbrs

        # local training
        fresh, losses = {}, []
        for i in range(n):
            if not alive[i]:
                continue
            ctx = RoundContext(r, seed, models[i], cfg, client_id=shards[i].client_id, n_samples=len(shards[i]))
            delta, _, loss = trainer.train(models[i], shards[i], ctx)
            fresh[i] = models[i] + delta
            losses.append(loss)
        # exchange and mix: j's message reaches i only if j is alive this round
        deg = {i: len(believed(i)) for i in fresh}
        sent = 0
        new = {}
        for i in fresh:
            acc = fresh[i].clone()
            self_w = 1.0
            for j in believed(i):
                if alive[j]:
                    last_seen[(i, j)] = (fresh[j], deg[j])
                    sent += 1
                if (i, j) not in last_seen:
                    continue
                xj, dj = last_seen[(i, j)]
                w = 1.0 / (1.0 + max(deg[i], dj))
                acc += w * (xj - fresh[i])
                self_w -= w
            new[i] = acc
        for i, x in new.items():
            models[i] = x
        cum_bytes += sent * model_bytes
        live = [models[i] for i in range(n) if alive[i]]
        mean = torch.stack(live).mean(0)
        consensus = float(torch.stack([(x - mean).pow(2).sum() for x in live]).mean())
        row = {"round_id": r, "committed_round": r + 1, "alive": sum(alive), "train_loss": float(np.mean(losses)),
               "consensus_dist": consensus, "bytes_sent": sent * model_bytes, "cum_bytes": cum_bytes,
               "detected_dead": len(swim.first_detect), "false_positive_members": len(swim.false_positives)}
        if (r + 1) % int(cfg["eval"]["every"]) == 0 or r + 1 == int(cfg["rounds"]):
            m = trainer.evaluate(mean, ds.x_test, ds.y_test)
            row["test_acc"], row["test_loss"] = m["accuracy"], m["loss"]
            worst = min(trainer.evaluate(x, ds.x_test, ds.y_test)["accuracy"] for x in live[:4])
            row["worst_node_acc"] = worst
        run.log(row)
        if not a.quiet and "test_acc" in row:
            print(f"r{r:>3} acc={row['test_acc']:.4f} consensus={consensus:.3e} alive={sum(alive)}", flush=True)
    final = trainer.evaluate(mean, ds.x_test, ds.y_test)
    detect = {str(k): v - swim.crash_time[k] for k, v in swim.first_detect.items()}
    all_know = {str(k): v - swim.crash_time[k] for k, v in swim.all_detect.items()}
    run.finish(final_test_acc=final["accuracy"], final_model_sha256=tensor_hash(mean), detection_s=detect,
               all_know_s=all_know, false_positive_members=len(swim.false_positives), swim_messages=swim.messages)
    print(f"run {run.run_id}: {g['topology']} gap={gap:.3f} acc {final['accuracy']:.4f} -> {run.dir}")
    return run.run_id


if __name__ == "__main__":
    main(sys.argv[1:])
