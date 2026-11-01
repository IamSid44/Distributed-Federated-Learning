"""Run a grid of emulation experiments from one YAML file, skipping runs that already finished.

    python -m dfl.grid experiments/e8/grid.yaml [--dry-run] [--only-missing-count]

Grid file:
    base: ../spec_base.yaml          # config the grid starts from
    runner: dfl.emulation.run        # optional: any module whose main(argv) takes --config and overrides
    isolate: false                   # true: each run in a fresh process (large models: memory is freed)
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
interrupted grid resumes where it stopped. Several processes can work through one grid at once:
each run is claimed with an exclusive file in runs/_claims/ before it starts.
"""

from __future__ import annotations

import argparse
import importlib
import itertools
import json
import os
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    path = Path(a.grid)
    grid = yaml.safe_load(path.read_text())
    base = str((path.parent / grid["base"]).resolve())
    runs = expand(grid)
    seeds = grid.get("seeds", [0])
    runner = importlib.import_module(grid["runner"]) if grid.get("runner") else emu_run
    todo = [(n, ov, s) for n, ov, in runs for s in seeds if not finished(n, s)]
    print(f"{len(runs) * len(seeds)} runs in grid, {len(todo)} still to do", flush=True)
    failures = []
    claims = RUNS_ROOT / "_claims"
    claims.mkdir(parents=True, exist_ok=True)
    for i, (name, ov, seed) in enumerate(todo, 1):
        if a.dry_run:
            print(f"[{i}/{len(todo)}] {name} seed={seed}", flush=True)
            print("   ", " ".join(ov))
            continue
        claim = claims / f"{name}_s{seed}"
        try:  # another process of the same grid may already be on it
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        if finished(name, seed):
            continue
        print(f"[{i}/{len(todo)}] {name} seed={seed}", flush=True)
        argv = ["--config", base, "--quiet", f"name={name}", f"seed={seed}", *ov]
        try:
            if grid.get("isolate"):
                import subprocess

                mod = grid.get("runner", "dfl.emulation.run")
                subprocess.run([sys.executable, "-u", "-m", mod, *argv], check=True)
            else:
                runner.main(argv)
        except Exception:  # one broken run must not take the rest of the grid down
            import traceback

            traceback.print_exc()
            claim.unlink(missing_ok=True)  # free it for a retry
            failures.append(f"{name} seed={seed}")
            print(f"   FAILED: {name} seed={seed} (continuing)", flush=True)
    if failures:
        print(f"{len(failures)} run(s) failed: {failures}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
