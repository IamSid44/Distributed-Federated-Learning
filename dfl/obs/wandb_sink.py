"""Optional Weights & Biases mirror of the run registry.

`runs/<run_id>/metrics.jsonl` stays the source of truth; W&B is a convenience view. Everything here
is a no-op unless `DFL_WANDB=1` is set and `wandb` is installed, and no W&B error ever reaches a run.

Live: `Run` (dfl/runs.py) mirrors each row when one process owns the run (emulation, baselines).
Deployed runs are written by several coordinator replicas into one run directory, so they are
uploaded after the fact instead:

    python -m dfl.obs.wandb_sink runs/<run_id> [runs/<run_id> ...]    # or a glob, or --all

The W&B run id is derived from the DFL run id, so syncing a run twice updates it instead of
duplicating it. Project and entity come from `DFL_WANDB_PROJECT` (default `dfl`) and
`DFL_WANDB_ENTITY` (default: the logged-in user's).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml


def enabled() -> bool:
    if os.environ.get("DFL_WANDB", "").lower() not in ("1", "true", "yes"):
        return False
    try:
        import wandb  # noqa: F401
    except ImportError:
        return False
    return True


def _wandb_id(run_id: str) -> str:
    # W&B ids allow [A-Za-z0-9_-] and are limited in length; keep it readable and unique.
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in run_id)
    return safe[:48] + "-" + hashlib.sha1(run_id.encode()).hexdigest()[:8]


def _scalars(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, bool):
            out[k] = int(v)
        elif isinstance(v, (int, float, str)):
            out[k] = v
    return out


def _group(cfg: dict[str, Any]) -> str:
    name = str(cfg.get("name", "run"))
    return name.split("_")[0] if "_" in name else name


class Sink:
    """One W&B run; every method swallows errors (logged once to stderr)."""

    def __init__(self, run_id: str, cfg: dict[str, Any], meta: dict[str, Any] | None = None,
                 tags: list[str] | None = None):
        self._wb = None
        self._warned = False
        try:
            import wandb

            self._wb = wandb.init(
                project=os.environ.get("DFL_WANDB_PROJECT", "dfl"),
                entity=os.environ.get("DFL_WANDB_ENTITY") or None,
                id=_wandb_id(run_id), name=run_id, resume="allow",
                group=_group(cfg), job_type=str(cfg.get("mode", "run")),
                config={"dfl": cfg, "meta": meta or {}}, tags=tags or [],
                reinit=True, settings=wandb.Settings(silent=True),
            )
        except Exception as e:  # noqa: BLE001 - never let W&B break a run
            self._warn(e)

    def _warn(self, e: Exception) -> None:
        if not self._warned:
            print(f"[wandb] disabled for this run: {e!r}", file=sys.stderr)
            self._warned = True
        self._wb = None

    def log(self, row: dict[str, Any]) -> None:
        if self._wb is None:
            return
        try:
            data = _scalars(row)
            step = row.get("round", row.get("round_id"))  # emulation / deployment
            if isinstance(step, int) and step >= 0:
                self._wb.log(data, step=step)
            else:
                self._wb.log(data)
        except Exception as e:  # noqa: BLE001
            self._warn(e)

    def finish(self, summary: dict[str, Any] | None = None) -> None:
        if self._wb is None:
            return
        try:
            for k, v in _scalars(summary or {}).items():
                self._wb.summary[k] = v
            self._wb.finish()
        except Exception as e:  # noqa: BLE001
            self._warn(e)
        self._wb = None


def sync_run_dir(path: Path, tags: list[str] | None = None) -> bool:
    """Upload a finished run directory (config, meta, metrics.jsonl) as one W&B run."""
    metrics = path / "metrics.jsonl"
    if not metrics.exists():
        return False
    cfg_file = path / "config.yaml"
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
    meta_file = path / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    sink = Sink(path.name, cfg or {}, meta, tags=(tags or []) + ["synced"])
    if sink._wb is None:
        return False
    seen_step = -1
    for line in metrics.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        r = row.get("round", row.get("round_id"))
        if isinstance(r, int) and r <= seen_step:  # W&B steps must increase; replicas may repeat rows
            continue
        if isinstance(r, int):
            seen_step = r
        sink.log(row)
    sink.finish({k: v for k, v in meta.items() if k not in ("run_id",)})
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run directories or globs")
    ap.add_argument("--all", action="store_true", help="every directory under runs/ with metrics.jsonl")
    ap.add_argument("--tag", action="append", default=[], help="extra W&B tag (repeatable)")
    a = ap.parse_args(argv)
    os.environ.setdefault("DFL_WANDB", "1")
    if not enabled():
        print("wandb is not installed (pip install wandb) or DFL_WANDB is off", file=sys.stderr)
        return 2
    paths: list[Path] = []
    if a.all:
        root = Path(__file__).resolve().parents[2] / "runs"
        paths = sorted(p.parent for p in root.glob("*/metrics.jsonl"))
    for pat in a.runs:
        paths += [Path(p) for p in sorted(glob.glob(pat))] or [Path(pat)]
    ok = sum(sync_run_dir(p, a.tag) for p in paths)
    print(f"synced {ok} of {len(paths)} runs")
    return 0 if ok == len(paths) else 1


if __name__ == "__main__":
    raise SystemExit(main())
