"""CLI: run one federated experiment in emulation.

    python -m dfl.emulation.run --config experiments/e1/iid.yaml [key=value ...]
"""

from __future__ import annotations

import argparse
import sys

from dfl.config import load_config
from dfl.emulation.fedbuff import FedBuff
from dfl.emulation.sync import Federation
from dfl.runs import Run


def _fmt(row: dict) -> str:
    acc = f" acc={row['test_acc']:.4f}" if "test_acc" in row else ""
    tag = f"r{row['round_id']:>4}"
    if row["outcome"] == "abort":
        return f"{tag} ABORT accepted={row['accepted']} late={row['late']} dropped={row['dropped']}"
    if row["outcome"] == "diverged":
        return f"{tag} DIVERGED: the aggregate was not finite or overflowed; stopping"
    return (f"{tag} commit#{row['committed_round']:<4} acc_n={row['accepted']}/{row['cohort']} "
            f"late={row['late']} loss={row['train_loss']:.4f}{acc} t={row['sim_clock_s']:.1f}s")


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=False)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    run = Run(cfg)
    fed = FedBuff(cfg) if cfg["async"]["enabled"] else Federation(cfg)
    run.write_json("split.json", fed.split_manifest())
    run.meta.update({"n_params": fed.n_params, "split_sha256": fed.split.digest(), "device": str(fed.device)})

    def log(row: dict) -> None:
        run.log(row)
        if not a.quiet:
            print(_fmt(row), flush=True)

    fed.run(log)
    final = fed.trainer.evaluate(fed.global_model, fed.ds.x_test, fed.ds.y_test)
    from dfl.common.hashing import tensor_hash
    from dfl.common.serialize import vector_to_bytes

    (run.dir / "final_model.safetensors").write_bytes(vector_to_bytes(fed.global_model))  # for E0

    if cfg["async"]["enabled"]:
        run.meta.update({"staleness_hist": fed.staleness_hist, "sim_clock_s": fed.sim_clock})
    dp = cfg["dp"]
    if dp["mode"] != "off":
        from dfl.privacy.accounting import epsilon

        sigma = float(dp["sigma"])
        eps = epsilon(sigma, fed.sample_rate, fed.committed, float(dp["delta"])) if sigma > 0 else float("inf")
        run.meta.update({"epsilon": eps, "dp_sample_rate": fed.sample_rate, "dp_cohort": fed.dp_cohort})
    if dp["mia"]:
        from dfl.privacy.mia import loss_threshold

        members = [fed.by_id[c].shard for c in sorted(fed.participants)]
        run.meta.update(loss_threshold(fed.trainer, fed.global_model, members, fed.ds.x_test, fed.ds.y_test,
                                       fed.seed))

    # diverged: an update blew the model up (non-finite or out of fixed-point range) and the run
    # stopped there; the reported model is the last finite one.
    # stalled: rounds kept aborting (fewer than K clients could make the deadline) until the
    # attempt budget ran out; the reported model is the last committed one.
    run.finish(final_test_acc=final["accuracy"], final_test_loss=final["loss"], diverged=fed.diverged,
               stalled=fed.stalled,
               final_model_sha256=tensor_hash(fed.global_model), committed=fed.committed,
               attempts=fed.round_id)
    extra = "".join(f" {k}={run.meta[k]:.3f}" for k in ("epsilon", "mia_auc_sample", "mia_auc_client")
                    if k in run.meta)
    print(f"run {run.run_id}: final acc {final['accuracy']:.4f}{extra}  -> {run.dir}")
    return run.run_id


if __name__ == "__main__":
    main(sys.argv[1:])
