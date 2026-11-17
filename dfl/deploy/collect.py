"""Gather a multi-node run into one run directory that the checkers and analysis already read.

    python -m dfl.deploy.collect push  --plan PLAN [--host auto|H]   # on every node (srun)
    python -m dfl.deploy.collect merge --plan PLAN                   # once, on the shared FS
    python -m dfl.deploy.collect merge RUN_DIR [--sources DIR ...]

push copies the node-local directory <local_root>/ to <shared_root>/procs/<host>/.
merge rebuilds <shared_root>/ from every procs/<host>/ (or from --sources, e.g. the one local
directory of a laptop run):
  config.yaml, meta.json         from the node(s) that have them (latest `finished` meta wins)
  coordinator_events.jsonl,      concatenated over nodes, sorted by time, exact duplicate lines
  submissions.jsonl              dropped
  metrics.jsonl / .parquet       one row per round_id, preferring a row the round's own leader
                                 wrote over one a later leader backfilled from the log
  state/<replica>/raft, state/clients/*, blobs/b*    moved (copied with --copy) from the nodes
  obs/*.jsonl, chaos.jsonl       concatenated per file name
Idempotent: what was already moved is skipped.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

from dfl.deploy import plan_schema

RUN_FILES = ("coordinator_events.jsonl", "submissions.jsonl")


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a torn last line of a killed process
                continue
    return out


def push(plan: dict, host: str) -> Path:
    src = Path(plan["local_root"])
    dst = Path(plan["shared_root"]) / "procs" / host
    dst.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dst.resolve() and src.exists():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    return dst


def _merge_lines(files: list[Path], out: Path, key: str = "t") -> int:
    seen: set[str] = set()
    rows: list[tuple[float, int, str]] = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
            if not line.strip() or line in seen:
                continue
            seen.add(line)
            try:
                t = float(json.loads(line).get(key) or json.loads(line).get("ts") or 0.0)
            except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
                continue
            rows.append((t, len(rows), line))
    rows.sort()
    if rows or files:
        out.write_text("".join(x[2] + "\n" for x in rows), encoding="utf-8")
    return len(rows)


def merge_metrics(row_lists: list[list[dict]]) -> list[dict]:
    """One row per round_id: a non-backfilled row wins; among equals, the first seen."""
    best: dict[int, dict] = {}
    for rows in row_lists:
        for r in rows:
            rid = r.get("round_id")
            if rid is None:
                continue
            cur = best.get(rid)
            if cur is None or ("backfilled_by" in cur and "backfilled_by" not in r):
                best[rid] = r
    return [best[k] for k in sorted(best)]


def _move_tree(src: Path, dst: Path, copy: bool) -> None:
    """Move (or copy) src into dst, merging directories; existing files in dst are kept."""
    if not src.exists():
        return
    if src.is_file():
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            (shutil.copy2 if copy else shutil.move)(str(src), str(dst))
        return
    if not dst.exists() and not copy:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return
    dst.mkdir(parents=True, exist_ok=True)
    for child in src.iterdir():
        _move_tree(child, dst / child.name, copy)


def merge(run_dir: str | Path, sources: list[str | Path] | None = None, copy: bool = False) -> dict:
    """Rebuild run_dir from node directories (default run_dir/procs/*). Returns a summary."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    srcs = [Path(s) for s in sources] if sources else sorted(p for p in (run_dir / "procs").glob("*") if p.is_dir())
    runs = [s / "run" for s in srcs]

    for r in runs:
        if (r / "config.yaml").exists():
            if not (run_dir / "config.yaml").exists():
                shutil.copy2(r / "config.yaml", run_dir / "config.yaml")
            break
    metas = [json.loads((r / "meta.json").read_text()) for r in runs if (r / "meta.json").exists()]
    if metas:
        meta = max(metas, key=lambda m: m.get("finished", 0.0))
        meta["merged_from"] = [s.name for s in srcs]
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))

    counts = {}
    for name in RUN_FILES:
        files = sorted(f for r in runs for f in r.glob(name.replace(".jsonl", "*.jsonl")))
        counts[name] = _merge_lines(files, run_dir / name)

    rows = merge_metrics([_rows(r / "metrics.jsonl") for r in runs])
    if rows:
        (run_dir / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        try:
            import pandas as pd

            pd.DataFrame(rows).to_parquet(run_dir / "metrics.parquet")
        except ImportError:
            pass
    counts["metrics.jsonl"] = len(rows)

    for s in srcs:
        _move_tree(s / "state", run_dir / "state", copy)
        _move_tree(s / "blobs", run_dir / "blobs", copy)
    obs: dict[str, list[Path]] = {}
    for s in srcs:
        for f in sorted((s / "obs").glob("*.jsonl")):
            obs.setdefault(f.name, []).append(f)
    for name, files in obs.items():
        (run_dir / "obs").mkdir(exist_ok=True)
        _merge_lines(files, run_dir / "obs" / name, key="ts")
    chaos = [s / "chaos.jsonl" for s in srcs if (s / "chaos.jsonl").exists()]
    if chaos:
        _merge_lines([*chaos, run_dir / "chaos.jsonl"], run_dir / "chaos.jsonl")
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text()) if (run_dir / "config.yaml").exists() else {}
    return {"run_dir": str(run_dir), "sources": [str(s) for s in srcs], "counts": counts,
            "finished": bool(metas), "name": cfg.get("name")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push")
    p.add_argument("--plan", required=True)
    p.add_argument("--host", default="auto")
    m = sub.add_parser("merge")
    m.add_argument("run_dir", nargs="?")
    m.add_argument("--plan", default=None)
    m.add_argument("--sources", nargs="*", default=None)
    m.add_argument("--copy", action="store_true", help="copy state and blobs instead of moving them")
    a = ap.parse_args(argv)
    if a.cmd == "push":
        from dfl.deploy.agent import find_host

        plan = plan_schema.load(a.plan)
        host = find_host(plan, a.host)
        print(f"pushed {plan['local_root']} -> {push(plan, host)}")
        return 0
    if not (a.run_dir or a.plan):
        ap.error("merge needs RUN_DIR or --plan")
    run_dir = a.run_dir or plan_schema.load(a.plan)["shared_root"]
    print(json.dumps(merge(run_dir, a.sources, copy=a.copy), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
