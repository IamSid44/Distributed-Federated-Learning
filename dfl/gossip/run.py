"""CLI for E14 gossip learning.

Emulation, one run or a whole grid (a YAML with `axes`, same format as dfl.grid; finished runs
are skipped, so an interrupted sweep resumes):

    python -m dfl.gossip.run --config experiments/e14/topo.yaml [--dry-run] [key=value ...]
    python -m dfl.gossip.run --config experiments/spec_base.yaml gossip.topology=ring clients.n=16

Deployment smoke test: N gossip peers (dfl.gossip.node) as local processes over gRPC:

    python -m dfl.gossip.run --local 4 --config experiments/spec_base.yaml gossip.steps=20

SWIM simulator: python -m dfl.gossip.swim_sim (see that module).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

from dfl.config import load_config


def load_compressor(cfg: dict[str, Any]):
    """compress(vec, state) -> (vec_hat, nbytes) from cfg.compress, or None for kind none."""
    c = cfg.get("compress") or {}
    if c.get("kind", "none") == "none":
        return None
    from dfl.plugins import compress as mod  # WP12

    for name in ("build_compressor", "build"):
        fn = getattr(mod, name, None)
        if fn is not None:
            return fn(c)
    raise ImportError("dfl.plugins.compress has no build_compressor(cfg)")


def _fmt(row: dict) -> str:
    acc = f" acc={row['test_acc']:.4f} nodes={row['node_acc_mean']:.4f}" if "test_acc" in row else ""
    return (f"step {row['step']:>4} alive={row['alive']:<3} loss={row['train_loss']:.4f} "
            f"cons={row['consensus']:.3e} gap={row['spectral_gap']:.4f} "
            f"msgs/node={row['msgs_per_node']:.0f}{acc} t={row['sim_clock_s']:.1f}s")


def run_one(cfg: dict[str, Any], quiet: bool = False) -> str:
    from dfl.common.serialize import vector_to_bytes
    from dfl.gossip.dpsgd import Gossip, gossip_cfg
    from dfl.runs import Run

    cfg = {**cfg, "gossip": gossip_cfg(cfg)}  # log the resolved gossip block, extras included
    run = Run(cfg)
    g = Gossip(cfg)
    g.compressor = load_compressor(cfg)
    run.write_json("split.json", g.split_manifest())
    run.meta.update({"n_params": g.n_params, "split_sha256": g.split.digest(), "device": str(g.device),
                     "spectral_gap_initial": g.gap, "mode": g.mode, "topology": g.topo.kind,
                     "batched": getattr(g, "batched", None) is not None})

    def log(row: dict) -> None:
        run.log(row)
        if not quiet:
            print(_fmt(row), flush=True)

    g.run(log)
    (run.dir / "final_model.safetensors").write_bytes(vector_to_bytes(g.global_model))
    s = g.summary()
    run.finish(**s)
    print(f"run {run.run_id}: mean-model acc {s['final_test_acc']:.4f} after {s['steps']} steps, "
          f"{s['msgs_per_node']:.0f} msgs/node -> {run.dir}", flush=True)
    return run.run_id


def run_grid(path: Path, overrides: list[str], dry_run: bool = False) -> None:
    from dfl.grid import expand, finished

    grid = yaml.safe_load(path.read_text())
    base = (path.parent / grid["base"]).resolve()
    runs = expand(grid)
    seeds = grid.get("seeds", [0])
    todo = [(n, ov, s) for n, ov in runs for s in seeds if not finished(n, s)]
    print(f"{len(runs) * len(seeds)} runs in grid, {len(todo)} still to do", flush=True)
    failures = []
    for i, (name, ov, seed) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {name} seed={seed}", flush=True)
        if dry_run:
            print("   ", " ".join(ov + overrides))
            continue
        try:
            run_one(load_config(base, [f"name={name}", f"seed={seed}", *ov, *overrides]), quiet=True)
        except Exception:  # one broken run must not take the rest of the grid down
            import traceback

            traceback.print_exc()
            failures.append(f"{name} seed={seed}")
    if failures:
        print(f"{len(failures)} run(s) failed: {failures}", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="grid: list the runs without running them")
    ap.add_argument("--local", type=int, metavar="N", help="launch N gossip peer processes on localhost")
    ap.add_argument("--base-port", type=int, default=7300)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    if a.local:
        from dfl.gossip.node import launch_local

        sys.exit(launch_local(a.local, a.config, a.overrides, a.base_port, a.timeout_s))
    if a.config and "axes" in (yaml.safe_load(Path(a.config).read_text()) or {}):
        run_grid(Path(a.config), a.overrides, a.dry_run)
        return
    run_one(load_config(a.config, a.overrides), a.quiet)


if __name__ == "__main__":
    main(sys.argv[1:])
