"""Run a grid of emulation experiments from one YAML file, skipping runs that already finished.

    python -m dfl.grid experiments/e8/grid.yaml [--dry-run] [--list] [--shard i/n] [--seeds 0 1 2]
        [--runner emulation|gossip|unlearning]

Grid file:
    base: ../spec_base.yaml          # config the grid starts from
    name: e8                         # run names become e8_<axis values>
    seeds: [0]
    fixed: {clients.n: 20, ...}      # dotted overrides applied to every run
    axes:                            # every combination of one entry per axis
      split:   {iid: {split.kind: iid}, dir0.5: {split.kind: dirichlet, split.alpha: 0.5}}
      defense: {fedavg: {aggregation.aggregator: fedavg}, median: {...}}
    extra:                           # single runs added to the product (e.g. no-attack baselines)
      - {split: iid, defense: fedavg, attack: none}
    extra_axes:                      # axis values used only by `extra` runs
      defense: {none: {aggregation.aggregator: fedavg}}

An axis value maps to a dict of dotted overrides; a value of `null` means "no overrides".
A run is skipped when runs/ already holds a finished run with the same name and seed, so an
interrupted grid resumes where it stopped.

--list prints every run with its index and whether it is done. --shard i/n keeps runs i, i+n, i+2n, ...
of that fixed order (the partition is over all runs, finished or not, so shards never shift as runs
complete); n shards together cover every run exactly once, which is how a SLURM array (one task per
shard, scripts/slurm/array_grid.sbatch) splits a grid. --seeds replaces the grid file's seeds.
--runner picks what executes one run: the federation emulator (default), a gossip run (dfl.gossip.run)
or an unlearning comparison (dfl.unlearning, E12); all three share this file format.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import yaml

from dfl.emulation import run as emu_run
from dfl.runs import RUNS_ROOT


def _flatten(prefix: str, value) -> list[str]:
    return [f"{prefix}={json.dumps(value)}"]  # JSON is valid YAML, and one line


def overrides_of(d: dict | None) -> list[str]:
    out = []
    for k, v in (d or {}).items():
        out += _flatten(k, v)
    return out


def finished(name: str, seed: int) -> bool:
    for d in RUNS_ROOT.glob(f"*_{name}_*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if cfg.get("name") == name and int(cfg.get("seed", -1)) == seed:
            return True
    return False


def expand(grid: dict) -> list[tuple[str, list[str]]]:
    axes: dict[str, dict] = grid["axes"]
    names = list(axes)
    product = itertools.product(*(list(axes[a]) for a in names))
    combos = [dict(zip(names, vals, strict=True)) for vals in product]
    combos += [dict(e) for e in grid.get("extra", [])]
    seen, out = set(), []
    for combo in combos:
        key = tuple(combo[a] for a in names)
        if key in seen:
            continue
        seen.add(key)
        name = "_".join([grid["name"], *[str(combo[a]) for a in names]])
        ov = overrides_of(grid.get("fixed"))
        for a in names:
            ov += overrides_of(axes[a].get(combo[a], grid.get("extra_axes", {}).get(a, {}).get(combo[a])))
        out.append((name, ov))
    return out


def all_runs(grid: dict, seeds: list[int] | None = None) -> list[tuple[str, list[str], int]]:
    """Every (name, overrides, seed) of the grid in the fixed order sharding and --list use."""
    seeds = grid.get("seeds", [0]) if seeds is None else seeds
    return [(n, ov, s) for n, ov in expand(grid) for s in seeds]


RUNNERS = ("emulation", "gossip", "unlearning")


def run_one(runner: str, base: str, name: str, seed: int, ov: list[str]) -> None:
    """Execute one grid entry with the chosen runner."""
    if runner == "emulation":
        emu_run.main(["--config", base, "--quiet", f"name={name}", f"seed={seed}", *ov])
    elif runner == "gossip":
        from dfl.config import load_config
        from dfl.gossip.run import run_one as gossip_run

        gossip_run(load_config(base, [f"name={name}", f"seed={seed}", *ov]), quiet=True)
    else:
        from dfl.unlearning import run_seed

        run_seed(seed, [f"name={name}", *ov], base=base)


def parse_shard(spec: str) -> tuple[int, int]:
    i, _, n = spec.partition("/")
    if not n.isdigit() or not i.isdigit() or int(n) < 1 or int(i) >= int(n):
        raise ValueError(f"--shard must look like i/n with 0 <= i < n, got {spec!r}")
    return int(i), int(n)


def shard_runs(runs: list, i: int, n: int) -> list:
    """Shard i of n: every n-th run starting at i. The n shards partition `runs`."""
    return runs[i::n]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true", help="print every run (index, name, seed, done/todo) and exit")
    ap.add_argument("--shard", help="i/n: run only shard i of n (SLURM_ARRAY_TASK_ID / SLURM_ARRAY_TASK_COUNT)")
    ap.add_argument("--seeds", type=int, nargs="+", help="replace the grid file's seeds")
    ap.add_argument("--runner", choices=RUNNERS, default="emulation")
    ap.add_argument("--only", nargs="*", help="keep only runs whose name contains one of these strings")
    a = ap.parse_args(argv)
    path = Path(a.grid)
    grid = yaml.safe_load(path.read_text())
    base = str((path.parent / grid["base"]).resolve())
    runs = all_runs(grid, a.seeds)
    if a.only:
        runs = [r for r in runs if any(o in r[0] for o in a.only)]
    indexed = list(enumerate(runs))
    if a.shard:
        i, n = parse_shard(a.shard)
        indexed = shard_runs(indexed, i, n)
    if a.list:
        for idx, (name, _, seed) in indexed:
            print(f"{idx}	{name}	seed={seed}	{'done' if finished(name, seed) else 'todo'}")
        return
    todo = [(n, ov, s) for _, (n, ov, s) in indexed if not finished(n, s)]
    print(f"{len(indexed)} runs in grid{f' shard {a.shard}' if a.shard else ''}, {len(todo)} still to do", flush=True)
    failures = []
    for i, (name, ov, seed) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {name} seed={seed}", flush=True)
        if a.dry_run:
            print("   ", " ".join(ov))
            continue
        try:
            run_one(a.runner, base, name, seed, ov)
        except Exception:  # one broken run must not take the rest of the grid down
            import traceback

            traceback.print_exc()
            failures.append(f"{name} seed={seed}")
            print(f"   FAILED: {name} seed={seed} (continuing)", flush=True)
    if failures:
        print(f"{len(failures)} run(s) failed: {failures}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
