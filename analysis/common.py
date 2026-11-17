"""Helpers for plot scripts: find runs by config name and load their metrics.

Every analysis script takes `--tag`: "" (default) is the original MNIST grids (run names `e2_...`),
`cifar` selects the CIFAR grids (`cifar_e2_...`), `femnist` the FEMNIST ones (`femnist_e1_...`).
Output files get the tag as prefix (figures/cifar_e2_summary.csv), so MNIST figures are untouched.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


# ---- tag / prefix handling ----------------------------------------------------------------------

def parse_args(doc: str, argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=doc.strip().splitlines()[0])
    ap.add_argument("--tag", default="", help="run-name tag: '' (MNIST, default), cifar, femnist")
    return ap.parse_args(argv)


def prefix(exp: str, tag: str = "") -> str:
    """Run-name prefix of experiment `exp` (e.g. 'e2') under `tag`: 'e2' or 'cifar_e2'."""
    return f"{tag}_{exp}" if tag else exp


def out_name(exp: str, stem: str, tag: str = "", ext: str = "png") -> Path:
    """figures/<tag_>e2_<stem>.<ext>"""
    return FIGS / f"{prefix(exp, tag)}_{stem}.{ext}"


@dataclass
class GridRun:
    dir: Path
    cfg: dict[str, Any]
    meta: dict[str, Any]
    parts: list[str]  # the name after the prefix, split on '_' (e.g. ['dir0.1', 'prox0.01'])

    @property
    def seed(self) -> int:
        return int(self.cfg["seed"])

    def metrics(self) -> pd.DataFrame:
        return metrics(self.dir)


def grid_runs(pfx: str) -> Iterator[GridRun]:
    """Finished runs whose config name starts with '<pfx>_' (so e2 never picks up cifar_e2 or e3 runs)."""
    for d in sorted(RUNS.glob(f"*_{pfx}_*")):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        name = str(cfg.get("name", ""))
        if name.startswith(pfx + "_"):
            yield GridRun(d, cfg, meta(d), name[len(pfx) + 1:].split("_"))


def describe(cfg: dict[str, Any], epochs: bool = True) -> str:
    """'N=100, cohort 20, K=14, E=2' for figure titles."""
    n = int(cfg["clients"]["n"])
    c = cfg["round"].get("cohort_size")
    cohort = f"cohort {int(c)}, " if c else ""
    e = f", E={cfg['train']['local_epochs']}" if epochs else ""
    return f"N={n}, {cohort}K={cfg['round']['min_participants']}{e}"


def ordered(values, preferred: list[str]) -> list:
    """Distinct `values`: those in `preferred` first (in that order), then the rest sorted."""
    vals = list(dict.fromkeys(values))
    return [v for v in preferred if v in vals] + sorted(v for v in vals if v not in preferred)
