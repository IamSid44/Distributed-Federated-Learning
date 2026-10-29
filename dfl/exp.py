"""Run every config of one experiment over several seeds, then its plot script.

    python -m dfl.exp E1 --seeds 0 1 2 [key=value ...]

Configs live in experiments/<id>/*.yaml. A config whose name ends in
"centralized" runs the centralized baseline instead of the federation.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

from dfl.baselines import centralized
from dfl.emulation import run as emu_run

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", help="e.g. E1")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--only", nargs="*", help="config stems to run, e.g. iid 2class")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)

    exp_dir = ROOT / "experiments" / a.experiment.lower()
    configs = sorted(exp_dir.glob("*.yaml"))
    if a.only:
        configs = [c for c in configs if c.stem in a.only]
    if not configs:
        raise SystemExit(f"no configs in {exp_dir}")

    for cfg_path in configs:
        name = (yaml.safe_load(cfg_path.read_text()) or {}).get("name", cfg_path.stem)
        entry = centralized.main if str(name).endswith("centralized") else emu_run.main
        for seed in a.seeds:
            print(f"=== {a.experiment} {cfg_path.stem} seed={seed}", flush=True)
            entry(["--config", str(cfg_path), "--quiet", f"seed={seed}", *a.overrides])

    plot = ROOT / "analysis" / f"{a.experiment.lower()}.py"
    if plot.exists() and not a.no_plot:
        subprocess.run([sys.executable, str(plot)], check=True)


if __name__ == "__main__":
    main(sys.argv[1:])
