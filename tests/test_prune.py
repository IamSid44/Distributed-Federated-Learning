import json

from dfl.deploy.prune import prune


def _run(tmp_path, checks):
    run = tmp_path / "run"
    for name in ("aa11", "bb22", "cc33"):
        p = run / "blobs" / "b1" / name[:2] / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 10)
    (run / "meta.json").write_text(json.dumps({"final_model_blob": "bb22"}))
    if checks is not None:
        (run / "checks.json").write_text(json.dumps(checks))
    return run


def test_prunes_all_but_the_final_model_after_passing_checks(tmp_path):
    run = _run(tmp_path, {"C1": ["pass", ""], "C7": ["n/a", ""]})
    assert prune(run).startswith("removed 2 blobs")
    assert sorted(p.name for p in run.glob("blobs/b1/*/*")) == ["bb22"]
    assert json.loads((run / "blobs_pruned.json").read_text())["removed"] == 2
    assert prune(run) == "already pruned"


def test_leaves_unverified_or_failed_runs_alone(tmp_path):
    run = _run(tmp_path, {"C1": ["pass", ""], "C3": ["FAIL", "mismatch"]})
    assert prune(run).startswith("skipped: failed checks")
    assert len(list(run.glob("blobs/b1/*/*"))) == 3
    assert prune(_run(tmp_path / "x", None)).startswith("skipped: no checks.json")


def test_dry_run_deletes_nothing(tmp_path):
    run = _run(tmp_path, {"C1": ["pass", ""]})
    assert prune(run, dry_run=True).startswith("would remove 2")
    assert len(list(run.glob("blobs/b1/*/*"))) == 3 and not (run / "blobs_pruned.json").exists()
