"""Centralized baseline: same model, same optimiser, all data in one place.

Matched compute: `rounds * local_epochs` epochs over the full training set, the
same number of passes each sample gets under full-participation FedAvg. Test
accuracy is logged every `local_epochs` epochs (one "round equivalent") so the
curve lines up with FedAvg's per-round curve.

    python -m dfl.baselines.centralized --config experiments/e1/centralized.yaml
"""

from __future__ import annotations

import argparse
import sys

import torch

from dfl.common.hashing import tensor_hash
from dfl.common.seeds import set_global_determinism
from dfl.config import load_config
from dfl.data.datasets import load_dataset
from dfl.interfaces import RoundContext, Shard
from dfl.plugins.trainers.sgd import SGDTrainer
from dfl.runs import Run


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    cfg["mode"] = "centralized"
    run = Run(cfg)

    seed = int(cfg["seed"])
    set_global_determinism(seed)
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    ds = load_dataset(cfg["dataset"]["name"]).to(device)
    E = int(cfg["train"]["local_epochs"])
    tcfg = dict(cfg["train"], local_epochs=1, max_local_steps=None)
    trainer = SGDTrainer(tcfg, ds.input_shape[0], ds.num_classes, device)
    model = trainer.init_model(seed)
    full = Shard("central", ds.x_train, ds.y_train)

    total_epochs = int(cfg["rounds"]) * E
    for epoch in range(total_epochs):
        ctx = RoundContext(epoch, seed, model, cfg, client_id="central", n_samples=len(full))
        delta, _, loss = trainer.train(model, full, ctx)
        model = model + delta
        if (epoch + 1) % E == 0:
            m = trainer.evaluate(model, ds.x_test, ds.y_test)
            row = {"round_equiv": (epoch + 1) // E, "epoch": epoch + 1, "train_loss": loss,
                   "test_loss": m["loss"], "test_acc": m["accuracy"]}
            run.log(row)
            if not a.quiet:
                print(f"epoch {epoch + 1:>4} (round eq {row['round_equiv']}) "
                      f"loss={loss:.4f} acc={m['accuracy']:.4f}", flush=True)

    final = trainer.evaluate(model, ds.x_test, ds.y_test)
    run.finish(final_test_acc=final["accuracy"], final_test_loss=final["loss"],
               final_model_sha256=tensor_hash(model), epochs=total_epochs)
    print(f"run {run.run_id}: final acc {final['accuracy']:.4f}  -> {run.dir}")
    return run.run_id


if __name__ == "__main__":
    main(sys.argv[1:])
