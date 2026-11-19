"""Free disk after a deployed run has been verified: keep the final model blob, delete the other blobs.

    python -m dfl.deploy.prune RUN_DIR [RUN_DIR ...] [--force] [--dry-run]

A deployed run keeps every model and update it produced in RUN_DIR/blobs/b*/ (100-250 MB for a small run),
which is what the post-run checkers need to re-verify each round bit for bit (C3, C4). Once they have run and
nothing failed (RUN_DIR/checks.json), only the final model is still needed (its hash is in meta.json and
is what C10 compares across runs). A run without checks.json, or with a failed check, is left alone unless
--force. What was removed is recorded in RUN_DIR/blobs_pruned.json; re-running the checkers afterwards
reports C3 as n/a ("blobs garbage-collected or missing"), not as a failure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dfl.checkers.post import FAIL


def prune(run_dir: Path, force: bool = False, dry_run: bool = False) -> str:
    checks, meta = run_dir / "checks.json", run_dir / "meta.json"
    if (run_dir / "blobs_pruned.json").exists():
        return "already pruned"
    if not meta.exists():
        return "skipped: no meta.json (unfinished run)"
    if not force:
        if not checks.exists():
            return "skipped: no checks.json (checkers not run)"
        failed = [k for k, (status, _) in json.loads(checks.read_text()).items() if status == FAIL]
        if failed:
            return f"skipped: failed checks {failed}"
    keep = json.loads(meta.read_text()).get("final_model_blob")
    removed, freed = 0, 0
    for blob in (p for p in run_dir.glob("blobs/b*/*/*") if p.is_file()):
        if keep and blob.name == keep:
            continue
        removed += 1
        freed += blob.stat().st_size
        if not dry_run:
            blob.unlink()
    if not dry_run:
        (run_dir / "blobs_pruned.json").write_text(json.dumps(
            {"kept": keep, "removed": removed, "bytes_freed": freed}, indent=1))
    return f"{'would remove' if dry_run else 'removed'} {removed} blobs, {freed / 1e6:.0f} MB (kept final model {keep})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--force", action="store_true", help="prune even without passing checks")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    for r in a.runs:
        print(f"{r.name}: {prune(r, a.force, a.dry_run)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
