"""Rough ETA for the grid queue: cost of a run ~ local SGD steps it executes (rounds x clients training per
round x epochs x batches per client), calibrated on the runs that finished in the last WINDOW minutes.

    python scripts/server/eta.py [--window 60] experiments/e1/cifar_grid.yaml ...
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import yaml

from dfl.config import load_config
from dfl.data.datasets import load_dataset
from dfl.grid import all_runs, finished
from dfl.runs import RUNS_ROOT

_N_TRAIN: dict[str, int] = {}


def n_train(name: str) -> int:
    if name not in _N_TRAIN:
        _N_TRAIN[name] = len(load_dataset(name).y_train)
    return _N_TRAIN[name]


def steps(cfg: dict) -> float:
    n = int(cfg["clients"]["n"])
    per_round = int(cfg["round"].get("cohort_size") or n)
    spc = n_train(cfg["dataset"]["name"]) / n
    t = cfg["train"]
    batches = math.ceil(spc / int(t["batch_size"]))
    if t.get("max_local_steps"):
        batches = min(batches, int(t["max_local_steps"]))
    return float(cfg["rounds"]) * per_round * int(t["local_epochs"]) * batches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=60.0, help="minutes of finished runs to calibrate on")
    ap.add_argument("grids", nargs="+")
    a = ap.parse_args()
    now = time.time()
    done_steps, n_done = 0.0, 0
    for meta in RUNS_ROOT.glob("2026*/meta.json"):
        if now - meta.stat().st_mtime > a.window * 60:
            continue
        try:
            done_steps += steps(yaml.safe_load((meta.parent / "config.yaml").read_text()))
            n_done += 1
        except Exception:  # noqa: BLE001  (non-emulation runs: FedLoRA etc.)
            continue
    rate = done_steps / (a.window * 60)
    print(f"calibration: {n_done} runs finished in the last {a.window:.0f} min, {rate:,.0f} client-steps/s overall")
    total = 0.0
    for g in a.grids:
        grid = yaml.safe_load(Path(g).read_text())
        base = str((Path(g).parent / grid["base"]).resolve())
        todo = [(n, ov, s) for n, ov, s in all_runs(grid) if not finished(n, s)]
        st = sum(steps(load_config(base, [*ov, f"name={n}", f"seed={s}"])) for n, ov, s in todo)
        total += st
        hours, cum = st / max(rate, 1) / 3600, total / max(rate, 1) / 3600
        print(f"{g:<40} {len(todo):>4} todo  {hours:6.1f} h  (cumulative {cum:6.1f} h)")


if __name__ == "__main__":
    main()
