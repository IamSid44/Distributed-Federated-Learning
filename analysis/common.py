"""Helpers for plot scripts: find runs by config name and load their metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

RUNS = Path(__file__).resolve().parents[1] / "runs"
FIGS = Path(__file__).resolve().parents[1] / "figures"


def runs_named(name: str) -> list[Path]:
    """Finished runs whose config `name` equals `name`, oldest first."""
    out = []
    for d in sorted(RUNS.glob(f"*_{name}_*")):
        if not (d / "meta.json").exists():
            continue
        if yaml.safe_load((d / "config.yaml").read_text()).get("name") == name:
            out.append(d)
    return out


def metrics(run_dir: Path) -> pd.DataFrame:
    return pd.read_json(run_dir / "metrics.jsonl", lines=True)


def meta(run_dir: Path) -> dict:
    return json.loads((run_dir / "meta.json").read_text())


def latest_per_seed(name: str) -> dict[int, Path]:
    """Most recent finished run of `name` for each seed."""
    by_seed: dict[int, Path] = {}
    for d in runs_named(name):
        seed = yaml.safe_load((d / "config.yaml").read_text())["seed"]
        by_seed[int(seed)] = d
    return by_seed
