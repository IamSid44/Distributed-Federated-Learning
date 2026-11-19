"""dfl.exp dispatch through the registry, and dfl.grid sharding."""

from pathlib import Path

import pytest
import yaml

from dfl import exp, grid

ROOT = Path(__file__).resolve().parents[1]
REG = exp.load_registry()


def runs(exp_id: str, variant: str | None = None, seeds: list[int] | None = None) -> int:
    return exp.build_plan(REG, exp_id, variant, seeds).n_runs


def test_every_experiment_e0_to_e14_is_registered():
    assert {f"E{i}" for i in range(15)} <= set(REG["experiments"])
    assert "RAFT" in REG["experiments"]


def test_registry_paths_exist():
    for eid, e in REG["experiments"].items():
        for vname, var in e["variants"].items():
            for st in var["steps"]:
                assert st["kind"] in exp.KINDS, (eid, vname)
                for key in ("grid", "config"):
                    if key in st:
                        assert (ROOT / st[key]).exists(), (eid, vname, st[key])
                for key in ("configs", "scenarios"):
                    for c in st.get(key, []):
                        assert (ROOT / c).exists(), (eid, vname, c)
            for a in var["analysis"]:
                assert (ROOT / a["script"]).exists(), (eid, vname, a)


@pytest.mark.parametrize("exp_id, variant, expected", [
    ("E0", None, 3),                      # three seeds, each one emulation + one deployment run
    ("E1", "mnist", 5 * 3 + 3),           # five split configs + the centralized baseline, three seeds
    ("E1", "cifar", 5 * 3 + 3),
    ("E1", "femnist", 2 * 3 + 3),
    ("E2", "mnist", 3 * 4 * 3),           # 3 splits x 4 variants x 3 seeds
    ("E2", "cifar", 2 * 6 * 3),
    ("E3", "mnist", 2 * 4 * 3),
    ("E4", "mnist", 3 * 3 * 3 * 2),
    ("E5", "failpoints", 5 * (1 + 6 + 1 + 8)),  # 5 trials x (plain: none + 6 phases, secagg: none + 8 phases)
    ("E5", "chaos", 4),
    ("E5", "integration", 1),
    ("E8", "cifar", 378),                 # 7 defenses x 5 attacks x 3 fractions + 7 clean + 14 ALIE z=1/2, 3 seeds
    ("E8", "mnist", 378),
    ("E9", "inversion", 3),
    ("E9", "shadow", 1),
    ("E9", "mnist", 108 + 3 + 1),         # the grid (36 x 3), inversion (3 seeds), one shadow attack
    ("E10", "flat", 18),                  # 5 methods at rank 8 + naive / ffa at ranks 4 and 16, 2 seeds
    ("E10", "deploy", 2),                 # the deployed run and its emulated twin
    ("E10", "smoke", 1),
    ("E10", "sweep_0.5b", 10),
    ("E10", "headline_1.5b", 15),
    ("E10", "headline_es", 15),
    ("E11", None, (4 * 2 + 2) * 3),       # 4 methods x {clean, faulty} + 2 DP extras, 3 seeds
    ("E11", "deploy", 2 * 3),             # sync and async deployments, 3 seeds
    ("E12", None, 7 * 3),
    ("E13", None, 16 * 3),                # CIFAR uplink: 16 compressors, 3 seeds
    ("E13", "gossip", (9 + 3) * 3),       # CHOCO: 9 compressors + 3 gamma extras
    ("E13", "mnist", 8 * 3),
    ("E14", None, (5 * 3 + 2) * 3),       # 5 topologies x 3 sizes (sync) + 2 async extras
    ("E14", "churn", 3 * 3 * 2 * 3 + 900),  # D-PSGD churn grid + 900 SWIM simulations
    ("E14", "crash", 4 * 2 * 3),
    ("E7", "large", None),
    ("RAFT", None, 12000),
])
def test_dry_run_counts(exp_id, variant, expected):
    n = runs(exp_id, variant)
    if expected is not None:
        assert n == expected


def test_run_counts_match_the_grid_files():
    """The planned run count of a grid step equals what dfl.grid expands (names x seeds)."""
    for eid, e in REG["experiments"].items():
        for vname, var in e["variants"].items():
            plan = exp.build_plan(REG, eid, vname)
            for st, labels in zip(var["steps"], plan.runs, strict=True):
                if st["kind"] in exp.GRID_RUNNER:
                    g = yaml.safe_load((ROOT / st["grid"]).read_text())
                    assert len(labels) == len(grid.expand(g)) * len(g.get("seeds", [0])), (eid, vname)


def test_seeds_override_scales_the_run_count():
    assert runs("E2", "mnist", [0]) == 12
    assert runs("E8", "cifar", [0, 1]) == 378 // 3 * 2
    assert runs("E1", "mnist", [7]) == 6 and runs("E0", None, [0, 1]) == 2


def test_only_filter_applies_to_grids():
    plan = exp.build_plan(REG, "E8", "mnist", only=["krum"])
    assert 0 < plan.n_runs < 378
    assert all("krum" in r for r in plan.runs[0])


def test_default_variant_and_id_case():
    assert exp.resolve(REG, "e1", None)[:2] == ("E1", "mnist")
    assert exp.resolve(REG, "E10", None)[1] == "sweep_0.5b"
    with pytest.raises(SystemExit):
        exp.resolve(REG, "E99", None)
    with pytest.raises(SystemExit):
        exp.resolve(REG, "E1", "nope")


def test_grid_step_command_carries_the_grid_and_flags():
    st = REG["experiments"]["E12"]["variants"]["default"]["steps"][0]
    cmd = exp.step_commands(st, "E12", "default", [0, 1], [0, 1, 2], None, [], shard="1/4")[0]
    assert cmd[2:] == ["-m", "dfl.grid", "experiments/e12/grid.yaml", "--runner", "unlearning", "--seeds", "0", "1",
                       "--shard", "1/4"]
    st = REG["experiments"]["E8"]["variants"]["cifar"]["steps"][0]
    assert "--runner" not in exp.step_commands(st, "E8", "cifar", None, [0], None, [])[0]


def test_slurm_lines_use_array_jobs():
    plan = exp.build_plan(REG, "E8", "cifar")
    out = exp.slurm_script(plan, REG, None, None, [], None)
    assert "--array=0-1" in out and "--gres=gpu:1" in out and "array_grid.sbatch experiments/e8/cifar_grid.yaml" in out
    out = exp.slurm_script(plan, REG, None, None, [], 5)
    assert "--array=0-4" in out
    plan = exp.build_plan(REG, "E7", "large")
    out = exp.slurm_script(plan, REG, None, None, [], None)
    assert "--array=0-6" in out and "bench.sbatch" in out and "NS='10 20 50 100 200 500 1000'" in out
    out = exp.slurm_script(exp.build_plan(REG, "RAFT"), REG, None, None, [], None)
    assert "TOTAL=10000" in out and "raft_sim.sbatch" in out
    out = exp.slurm_script(exp.build_plan(REG, "E10", "sweep_0.5b"), REG, None, None, [], None)
    assert "--array=0-9%2" in out and "e10_gpu.sbatch" in out and "--prefetch" in out
    out = exp.slurm_script(exp.build_plan(REG, "E10", "flat"), REG, None, None, [], None)
    assert "dfl.fedlora.run_flat --grid experiments/e10/flat_grid.yaml --prefetch" in out and "--array=0-17%2" in out
    out = exp.slurm_script(exp.build_plan(REG, "E10", "deploy"), REG, None, None, [], None)
    assert "E10_MODE=deploy" in out and "e10_gpu.sbatch experiments/e10/deploy.yaml" in out
    out = exp.slurm_script(exp.build_plan(REG, "E9", "cifar"), REG, None, None, [], None)
    assert "--dependency=singleton" in out and "dfl.privacy.shadow --prefix cifar_e9" in out


def test_array_never_larger_than_the_grid():
    plan = exp.build_plan(REG, "E2", "mnist", [0], only=["quantity_weighted"])
    out = exp.slurm_script(plan, REG, [0], ["quantity_weighted"], [], 8)
    assert "--array=0-0" in out  # one run, one shard


def test_cli_dry_run_lists_total(capsys):
    exp.main(["E11", "--dry-run"])
    out = capsys.readouterr().out
    assert "total: 30 run(s)" in out and "dfl.grid experiments/e11/grid.yaml" in out
    exp.main(["E1", "--variant", "cifar", "--dry-run", "--backend", "slurm"])
    out = capsys.readouterr().out
    assert "total: 18 run(s)" in out and "sbatch --array" in out


def test_cli_list_and_overrides_check(capsys):
    exp.main(["--list"])
    out = capsys.readouterr().out
    assert "E13" in out and "E14" in out and "headline_1.5b" in out
    with pytest.raises(SystemExit):
        exp.main(["E8", "--dry-run", "rounds=2"])  # grids cannot take key=value overrides


def test_new_step_kinds_commands():
    v = REG["experiments"]
    st = v["E11"]["variants"]["deploy"]["steps"][0]
    assert exp.step_commands(st, "E11", "deploy", None, [0, 1, 2], None, [])[0][2:] == [
        "-m", "dfl.deploy.experiments", "e11", "--seeds", "0", "1", "2"]
    st = v["E10"]["variants"]["deploy"]["steps"][0]
    dep, twin = exp.step_commands(st, "E10", "deploy", None, [0], None, [])
    assert dep[2:5] == ["-m", "dfl.deploy.local", "--config"] and twin[2:4] == ["-m", "dfl.fedlora.run_flat"]
    st = v["E10"]["variants"]["flat"]["steps"][0]
    assert exp.step_commands(st, "E10", "flat", None, [0], None, [])[0][2:4] == ["-m", "dfl.fedlora.run_flat"]
    st = v["E9"]["variants"]["shadow"]["steps"][0]
    assert exp.step_commands(st, "E9", "shadow", None, [0], None, [])[0][2:] == [
        "-m", "dfl.privacy.shadow", "--prefix", "e9"]


def test_fedlora_grid_with_seeds_uses_a_derived_grid_without_writing_on_dry_run(tmp_path):
    st = REG["experiments"]["E10"]["variants"]["sweep_0.5b"]["steps"][0]
    cmd = exp.step_commands(st, "E10", "sweep_0.5b", [4, 5], [0], None, [], materialize=False)[0]
    path = cmd[cmd.index("--grid") + 1]
    assert path.startswith("runs/_exp/") and "s4-5" in path and not (ROOT / path).exists()


# ---------------------------------------------------------------------- dfl.grid sharding
GRIDS = sorted(p for p in (ROOT / "experiments").rglob("*.yaml") if "axes" in (yaml.safe_load(p.read_text()) or {}))


@pytest.mark.parametrize("path", GRIDS, ids=lambda p: p.relative_to(ROOT).as_posix())
@pytest.mark.parametrize("n", [1, 3, 8])
def test_shards_partition_every_run_exactly_once(path, n):
    g = yaml.safe_load(path.read_text())
    runs_ = grid.all_runs(g)
    names = [(name, seed) for name, _, seed in runs_]
    assert len(set(names)) == len(names)  # run names are unique, so finished() can tell them apart
    shards = [grid.shard_runs(runs_, i, n) for i in range(n)]
    got = sorted((name, seed) for sh in shards for name, _, seed in sh)
    assert got == sorted(names)
    assert max(map(len, shards)) - min(map(len, shards)) <= 1  # balanced


def test_parse_shard():
    assert grid.parse_shard("2/8") == (2, 8)
    for bad in ("8/8", "x", "1/0", "-1/3", "3"):
        with pytest.raises(ValueError):
            grid.parse_shard(bad)


def test_grid_cli_list_and_shard(capsys):
    path = str(ROOT / "experiments" / "e2" / "grid.yaml")
    grid.main([path, "--list"])
    full = capsys.readouterr().out.strip().splitlines()
    assert len(full) == 36
    seen = []
    for i in range(4):
        grid.main([path, "--list", "--shard", f"{i}/4"])
        seen += capsys.readouterr().out.strip().splitlines()
    assert sorted(seen) == sorted(full)
    grid.main([path, "--list", "--seeds", "5"])
    assert len(capsys.readouterr().out.strip().splitlines()) == 12


def test_grid_dry_run_shard_counts(capsys):
    path = str(ROOT / "experiments" / "e12" / "grid.yaml")
    grid.main([path, "--dry-run", "--shard", "0/7", "--runner", "unlearning"])
    assert "3 runs in grid shard 0/7" in capsys.readouterr().out
