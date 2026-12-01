"""Run registry: every run writes runs/<run_id>/ with its config, provenance and metrics."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from dfl.config import config_hash
from dfl.obs import emit, wandb_sink

RUNS_ROOT = Path(__file__).resolve().parents[1] / "runs"


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
            cwd=Path(__file__).resolve().parents[1],
        )
        sha = out.stdout.strip() if out.returncode == 0 else ""
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5,
            cwd=Path(__file__).resolve().parents[1],
        ).stdout.strip()
        return (sha or "nocommit") + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class Run:
    def __init__(self, cfg: dict[str, Any], root: Path = RUNS_ROOT, run_dir: Path | None = None):
        """New run under `root`, or attach to `run_dir` (several coordinator replicas share one
        run: whichever is leader appends the rows for the rounds it finishes)."""
        self.cfg = cfg
        self.cfg_hash = config_hash(cfg)
        if run_dir is None:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self.run_id = f"{stamp}_{cfg['name']}_{self.cfg_hash[:8]}"
            self.dir = root / self.run_id
            self.dir.mkdir(parents=True, exist_ok=False)
        else:
            self.dir = Path(run_dir)
            self.run_id = self.dir.name
            self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
        self.meta: dict[str, Any] = {
            "run_id": self.run_id,
            "config_sha256": self.cfg_hash,
            "git": git_sha(),
            "started": time.time(),
        }
        self._metrics = (self.dir / "metrics.jsonl").open("a", encoding="utf-8")
        self._rows: list[dict[str, Any]] = []
        # Optional W&B mirror (DFL_WANDB=1), only when this process owns the run: replicas that attach
        # to a shared run_dir are synced afterwards with `python -m dfl.obs.wandb_sink`.
        self._wandb = (wandb_sink.Sink(self.run_id, cfg, self.meta)
                       if run_dir is None and wandb_sink.enabled() else None)

    def log(self, row: dict[str, Any]) -> None:
        self._rows.append(row)
        self._metrics.write(json.dumps(row) + "\n")
        self._metrics.flush()
        emit.emit("metrics", **{"run_id": self.run_id, **row})  # live copy; metrics.jsonl stays the truth
        if self._wandb is not None:
            self._wandb.log(row)

    def write_json(self, name: str, obj: Any) -> None:
        (self.dir / name).write_text(json.dumps(obj, indent=1))

    def finish(self, **extra: Any) -> None:
        self.meta.update(extra)
        self.meta["finished"] = time.time()
        self.write_json("meta.json", self.meta)
        self._metrics.close()
        if self._wandb is not None:
            self._wandb.finish(self.meta)
            self._wandb = None
        # Read back the whole file: with replicated coordinators, rows come from several leaders.
        lines = (self.dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(x) for x in lines if x.strip()]
        if rows:
            try:
                import pandas as pd

                pd.DataFrame(rows).to_parquet(self.dir / "metrics.parquet")
            except ImportError:
                pass
