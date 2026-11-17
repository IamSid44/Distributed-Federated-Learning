"""E12: exact vs approximate unlearning of one client (WS8, emulation).

The client to forget is an outlier, so membership inference can see it: it holds canaries, random
noise images with random labels, which the model can only fit by memorising them. Non-members are
fresh canaries from the same distribution. It joins at round `join`.

  original   train `rounds` rounds with the client          (MIA AUC on its data should be > 0.5)
  retrain    train from scratch without it                  (the gold standard)
  exact      roll back to the checkpoint before its first round, re-execute the remaining rounds
             without it. All randomness derives from (seed, client, round), so this reproduces
             `retrain` bit for bit, at the cost of only the rounds since it joined.
  federaser  FedEraser (Liu et al. 2021): from the same checkpoint, replay every dt-th stored
             round; the remaining clients train cal_epochs to get a direction, the stored update
             gives the length (per layer), so the server takes (rounds - join) / dt steps

    python -m dfl.unlearning --seeds 0 1 2   ->  runs/<id>_e12/{results.json}
    python -m dfl.grid experiments/e12/grid.yaml --runner unlearning [--shard i/n]

Round bookkeeping uses the logged committed rounds, not `round_id == committed`: aborted attempts
advance the round id without committing. The rollback checkpoint is the model before the first
committed round at or after `join` (equal to the model at round id `join`), and the re-executed
rounds restart at round id `join` with `committed` set to the number of commits before it, so the
random streams (selection, dropout, batches) line up with the full retrain. Local epochs come from
train.local_epochs. Per-run knobs live under `unlearning:` (join, dt, cal_epochs, outlier_size).
"""

from __future__ import annotations

import argparse
import copy
import time

import torch

from dfl.common.flat import load_flat_
from dfl.common.hashing import tensor_hash
from dfl.common.seeds import torch_gen
from dfl.config import load_config
from dfl.emulation.sync import Federation
from dfl.interfaces import RoundContext, Shard
from dfl.privacy.mia import auc, per_sample_loss
from dfl.runs import Run

FORGET = 0  # client index to forget


def _outlier(fed: Federation, size: int) -> tuple[Shard, Shard]:
    """Canaries for the forgotten client, and as many fresh ones as non-members."""
    nc = fed.ds.num_classes
    g = torch_gen(fed.seed, "canaries", device=fed.device)
    lo, hi = float(fed.ds.x_train.min()), float(fed.ds.x_train.max())
    shape = (2 * size, *fed.ds.x_train.shape[1:])
    x = lo + (hi - lo) * torch.rand(shape, generator=g, device=fed.device)
    y = torch.randint(0, nc, (2 * size,), generator=g, device=fed.device)
    return Shard(fed.clients[FORGET].client_id, x[:size], y[:size]), Shard("nonmember", x[size:], y[size:])


def _evaluate(fed: Federation, model: torch.Tensor, member: Shard, nonmember: Shard) -> dict[str, float]:
    m = fed.trainer.evaluate(model, fed.ds.x_test, fed.ds.y_test)
    load_flat_(fed.trainer.model, model)
    lm = per_sample_loss(fed.trainer.model, member.x, member.y)
    ln = per_sample_loss(fed.trainer.model, nonmember.x, nonmember.y)
    fit = fed.trainer.evaluate(model, member.x, member.y)["accuracy"]
    return {"test_acc": m["accuracy"], "mia_auc": auc(-lm, -ln), "forget_fit": fit,
            "model_sha256": tensor_hash(model)}


def _layer_slices(fed: Federation) -> list[slice]:
    out, off = [], 0
    for v in fed.trainer.model.state_dict().values():
        out.append(slice(off, off + v.numel()))
        off += v.numel()
    return out


def samples_per_round(fed: Federation, epochs: int) -> int:
    """Client training samples one full round costs (every non-excluded client trains `epochs` epochs)."""
    return sum(len(c.shard) for c in fed.clients if not c.excluded) * epochs


def rollback_point(checkpoints: dict[int, torch.Tensor], join: int) -> tuple[int, int]:
    """(round id of the first committed round at or after `join`, commits before round id `join`).

    `checkpoints` maps the round id of every committed round to the model before it. Rounds that aborted
    leave the model unchanged, so the first checkpoint at or after `join` is the model at round id
    `join`; the commit count is read off the log rather than assumed equal to the round id."""
    later = [r for r in checkpoints if r >= join]
    if not later:
        raise ValueError(f"no round committed at or after join round {join}: nothing to roll back to")
    return min(later), sum(1 for r in checkpoints if r < join)


def run_seed(seed: int, overrides: list[str], base: str = "experiments/spec_base.yaml") -> dict:
    cfg = load_config(base, [
        "name=e12", f"seed={seed}", "clients.n=10", "round.min_participants=5", "rounds=30",
        "train.model=small_cnn", "train.local_epochs=2", "aggregation.weighting=uniform", "eval.every=10",
        *overrides])
    ucfg = cfg.get("unlearning") or {}
    join = int(ucfg.get("join", 10))
    cfg["sim"]["join"] = {FORGET: join}
    epochs = int(cfg["train"]["local_epochs"])
    dt = int(ucfg.get("dt", 2))
    cal_epochs = int(ucfg.get("cal_epochs", 1))
    outlier_size = int(ucfg.get("outlier_size", 100))
    run = Run(cfg)
    res: dict = {"seed": seed, "join": join, "rounds": int(cfg["rounds"]), "dt": dt, "cal_epochs": cal_epochs,
                 "local_epochs": epochs}

    def fresh(exclude: bool) -> tuple[Federation, Shard, Shard]:
        c = copy.deepcopy(cfg)
        if exclude:
            c["sim"]["exclude"] = [FORGET]
        fed = Federation(c)
        member, nonmember = _outlier(fed, outlier_size)
        fed.clients[FORGET].shard = member
        return fed, member, nonmember

    # original, storing checkpoints and every dt-th round's client updates
    fed, member, nonmember = fresh(exclude=False)
    checkpoints: dict[int, torch.Tensor] = {}
    stored: dict[int, dict[str, tuple[torch.Tensor, float]]] = {}
    since_join = [0]  # committed rounds seen at or after `join`; every dt-th of them is stored

    def observe(r: int, before: torch.Tensor, inputs) -> None:
        checkpoints[r] = before.detach().cpu().clone()
        if r >= join:
            if since_join[0] % dt == 0:
                stored[r] = {i.source_id: (i.vector.detach().cpu().clone(), i.weight) for i in inputs}
            since_join[0] += 1

    fed.observers.append(observe)
    t0 = time.perf_counter()
    fed.run()
    res["original"] = {"wall_s": time.perf_counter() - t0, **_evaluate(fed, fed.global_model, member, nonmember)}
    res["stored_bytes"] = sum(v.numel() * 4 for s in stored.values() for v, _ in s.values())
    forgot = fed.clients[FORGET].client_id

    # full retrain without the client
    fed_r, _, _ = fresh(exclude=True)
    t0 = time.perf_counter()
    fed_r.run()
    res["retrain"] = {"wall_s": time.perf_counter() - t0,
                      "client_samples": samples_per_round(fed_r, epochs) * fed_r.committed,
                      "server_steps": fed_r.committed, **_evaluate(fed_r, fed_r.global_model, member, nonmember)}

    # exact: roll back to the checkpoint before the client's first round, re-execute without it
    fed_e, _, _ = fresh(exclude=True)
    first_r, commits_before = rollback_point(checkpoints, join)
    fed_e.global_model = checkpoints[first_r].to(fed_e.device)
    fed_e.round_id, fed_e.committed = join, commits_before
    res["rollback"] = {"first_committed_round": first_r, "commits_before": commits_before}
    t0 = time.perf_counter()
    fed_e.run()
    res["exact"] = {"wall_s": time.perf_counter() - t0,
                    "client_samples": samples_per_round(fed_e, epochs) * (fed_e.committed - commits_before),
                    "server_steps": fed_e.committed - commits_before,
                    **_evaluate(fed_e, fed_e.global_model, member, nonmember)}
    res["exact_equals_retrain"] = res["exact"]["model_sha256"] == res["retrain"]["model_sha256"]

    # FedEraser: calibrated replay of the stored rounds
    fed_f, _, _ = fresh(exclude=True)
    cal = copy.deepcopy(cfg["train"])
    cal["local_epochs"] = cal_epochs
    fed_f.trainer.cfg = cal
    slices = _layer_slices(fed_f)
    w = checkpoints[first_r].to(fed_f.device)
    lr_s = float(cfg["aggregation"]["server_lr"])
    t0 = time.perf_counter()
    samples = 0
    for r in sorted(stored):
        num, den = torch.zeros_like(w), 0.0
        for c in fed_f.clients:
            if c.client_id == forgot or c.client_id not in stored[r]:
                continue
            old, weight = stored[r][c.client_id]
            old = old.to(w.device)
            ctx = RoundContext(r, seed, w, cfg, client_id=c.client_id, n_samples=len(c.shard))
            new, n_k, _ = fed_f.trainer.train(w, c.shard, ctx)
            samples += n_k * cal_epochs
            upd = torch.empty_like(new)
            for s in slices:  # direction from calibration, length from the stored update
                upd[s] = old[s].norm() * new[s] / new[s].norm().clamp_min(1e-12)
            num += weight * upd
            den += weight
        w = w + lr_s * num / den
    res["federaser"] = {"wall_s": time.perf_counter() - t0, "client_samples": samples,
                        "server_steps": len(stored), **_evaluate(fed_f, w, member, nonmember)}

    run.write_json("results.json", res)
    run.finish(**{k: res[k]["test_acc"] for k in ("original", "retrain", "exact", "federaser")},
               exact_equals_retrain=res["exact_equals_retrain"])
    for k in ("original", "retrain", "exact", "federaser"):
        r = res[k]
        print(f"seed {seed} {k:<10} acc={r['test_acc']:.4f} mia_auc={r['mia_auc']:.3f} "
              f"forget_fit={r['forget_fit']:.3f} wall={r['wall_s']:.1f}s", flush=True)
    print(f"seed {seed} exact == retrain bit for bit: {res['exact_equals_retrain']}", flush=True)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    for s in a.seeds:
        run_seed(s, a.overrides)


if __name__ == "__main__":
    main()
