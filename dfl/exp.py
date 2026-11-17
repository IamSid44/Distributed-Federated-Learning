"""Run one experiment (or one variant of it) by ID, dispatched through experiments/registry.yaml.

    python -m dfl.exp E1                         # default variant, local backend
    python -m dfl.exp E8 --variant cifar --seeds 0 1 2 --dry-run
    python -m dfl.exp E8 --variant cifar --backend slurm [--shards 2] [--out submit.sh]
    python -m dfl.exp --list

The registry maps every experiment to variants (mnist, cifar, femnist, ...), each a list of steps with
a runner kind (emulation grid, gossip grid, unlearning, centralized baseline, deployment driver,
SecAgg benchmark, gradient inversion, shadow-model MIA, FedLoRA (PEFT sweep, flat adapters, deployed),
SWIM / Raft simulators) and the analysis scripts to run
afterwards. `--dry-run` lists every run without starting anything. `--backend slurm` prints the sbatch
commands (array jobs: one task per grid shard, per FedLoRA entry, per benchmark size) instead of running;
`--out` also writes them to a file. Grids resume (finished runs are skipped) and shard
deterministically (`dfl.grid --shard i/n`), so the same command can be submitted again after a failure.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "experiments" / "registry.yaml"
DERIVED = ROOT / "runs" / "_exp"  # grids rewritten with --seeds, for runners that cannot take it

GRID_RUNNER = {"grid": "emulation", "gossip": "gossip", "unlearning": "unlearning"}  # kinds executed by dfl.grid
KINDS = (*GRID_RUNNER, "configs", "centralized", "fedlora", "fedlora_deploy", "deploy", "deploy_chaos",
         "secagg_bench", "inversion", "shadow", "swim_sim", "raft_sim")
FEDLORA_RUNNERS = {"peft": "dfl.fedlora.run", "flat": "dfl.fedlora.run_flat"}  # fedlora step `runner:`
SHARDS = {"gpu": 2, "cpu": 8}  # default array size: two GPUs, a handful of CPU nodes
SBATCH_SCRIPTS = "scripts/slurm"


def load_registry(path: Path = REGISTRY) -> dict[str, Any]:
    reg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for exp_id, exp in reg["experiments"].items():
        for vname, var in exp["variants"].items():
            for st in var["steps"]:
                if st["kind"] not in KINDS:
                    raise ValueError(f"{exp_id}/{vname}: unknown step kind {st['kind']!r}")
    return reg


def resolve(reg: dict[str, Any], exp_id: str, variant: str | None) -> tuple[str, str, dict[str, Any]]:
    """(canonical ID, variant name, variant dict) for an ID in any case."""
    table = {k.upper(): k for k in reg["experiments"]}
    if exp_id.upper() not in table:
        raise SystemExit(f"unknown experiment {exp_id!r}; known: {', '.join(reg['experiments'])}")
    key = table[exp_id.upper()]
    variants = reg["experiments"][key]["variants"]
    if variant is None:
        variant = next((n for n, v in variants.items() if v.get("default")), next(iter(variants)))
    if variant not in variants:
        raise SystemExit(f"{key} has no variant {variant!r}; known: {', '.join(variants)}")
    return key, variant, variants[variant]


# --------------------------------------------------------------------------------- run enumeration
def _flag_values(args: list[str], flag: str) -> list[str]:
    if flag not in args:
        return []
    out = []
    for x in args[args.index(flag) + 1:]:
        if x.startswith("--"):
            break
        out.append(x)
    return out


def _grid_entries(grid_path: str, seeds: list[int] | None, only: list[str] | None) -> list[tuple[str, int]]:
    from dfl.grid import all_runs

    grid = yaml.safe_load((ROOT / grid_path).read_text(encoding="utf-8"))
    runs = all_runs(grid, seeds)
    return [(n, s) for n, _, s in runs if not only or any(o in n for o in only)]


def _bench_runs(step: dict[str, Any]) -> list[str]:
    args = step["args"]
    schemes = (["classic"] if "--classic" in args or "--plus" not in args else []) \
        + (["plus"] if "--plus" in args else []) + (["plain"] if "--plain" in args else [])
    drops = _flag_values(args, "--drop") or ["0.0", "0.1", "0.2", "0.3"]
    reps = int((_flag_values(args, "--reps") or ["2"])[0])
    max_n = int((_flag_values(args, "--classic-max-n") or ["200"])[0])
    return [f"{sc} n={n} drop={d} rep={r}" for n in step["ns"] for sc in schemes
            if not (sc == "classic" and n > max_n) for d in drops for r in range(reps)]


def _swim_runs(step: dict[str, Any]) -> list[str]:
    sim = (yaml.safe_load((ROOT / step["config"]).read_text(encoding="utf-8")) or {}).get("swim_sim", {})
    out = []
    for n in sim.get("nodes", [16]):
        for loss in sim.get("loss", [0.0]):
            for churn in sim.get("churn_per_min", [0.0]):
                for sus in sim.get("suspect_s", [3.0]):
                    out += [f"swim n={n} loss={loss} churn={churn} suspect={sus} seed={s}"
                            for s in range(int(sim.get("seeds", 3)))]
    return out


def step_runs(step: dict[str, Any], seeds: list[int] | None, default_seeds: list[int],
              only: list[str] | None = None) -> list[str]:
    """Labels of the runs one step performs, in execution order. len() is the run count."""
    kind = step["kind"]
    sd = step.get("seeds") or seeds or default_seeds
    if kind in GRID_RUNNER or (kind == "fedlora" and "grid" in step):
        return [f"{n} seed={s}" for n, s in _grid_entries(step["grid"], seeds, only)]
    if kind == "fedlora":
        return [f"{step['config']}"]
    if kind == "fedlora_deploy":
        return [f"deploy {step['config']}", f"emulated twin {step['config']}"]
    if kind == "configs":
        return [f"{Path(c).stem} seed={s}" for c in step["configs"] for s in sd]
    if kind == "centralized":
        return [f"{Path(step['config']).stem} seed={s}" for s in sd]
    if kind == "inversion":
        return [f"inversion seed={s}" for s in sd]
    if kind == "shadow":
        return [f"shadow-model MIA on {step['prefix']}_*"]
    if kind == "deploy":
        if step["driver"] == "e0":
            return [f"e0 seed={s}" for s in sd]
        if step["driver"] == "e11":
            return [f"e11dep_{m}_s{s}" for s in sd for m in ("sync", "async")]
        from dfl.deploy.experiments import PHASES

        trials = len(seeds) if seeds else int(step.get("trials", 5))
        modes = step.get("modes", ["plain", "secagg"])
        return [f"e5_{m}_{p}_t{t}" for t in range(trials) for m in modes for p in ["none", *PHASES[m]]]
    if kind == "deploy_chaos":
        return [f"{Path(c).stem}" for c in step["scenarios"]]
    if kind == "secagg_bench":
        return _bench_runs(step)
    if kind == "swim_sim":
        return _swim_runs(step)
    if kind == "raft_sim":
        return [f"raft nodes={step.get('nodes', 3)} seed={i}" for i in range(int(step["sim_seeds"]))]
    raise AssertionError(kind)


# --------------------------------------------------------------------------------- commands
def _py(slurm: bool) -> list[str]:
    return ["python"] if slurm else [sys.executable, "-u"]


def _grid_for(step: dict[str, Any], seeds: list[int] | None, materialize: bool) -> str:
    """Path of the grid to pass to a runner that has no --seeds: a copy with the seeds replaced."""
    path = ROOT / step["grid"]
    if not seeds:
        return step["grid"]
    grid = yaml.safe_load(path.read_text(encoding="utf-8"))
    grid["seeds"] = list(seeds)
    grid["base"] = str((path.parent / grid["base"]).resolve())
    out = DERIVED / f"{path.parent.name}_{path.stem}_s{'-'.join(map(str, seeds))}.yaml"
    if materialize:
        DERIVED.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(grid, sort_keys=False), encoding="utf-8")
    return str(out.relative_to(ROOT)).replace("\\", "/")


def step_commands(step: dict[str, Any], exp: str, variant: str, seeds: list[int] | None,
                  default_seeds: list[int], only: list[str] | None, overrides: list[str], shard: str | None = None,
                  slurm: bool = False, materialize: bool = False) -> list[list[str]]:
    """The argv lists that run the step locally (or, with slurm=True, the same with a bare `python`)."""
    py = _py(slurm)
    kind = step["kind"]
    sd = step.get("seeds") or seeds or default_seeds
    if kind in GRID_RUNNER:
        cmd = [*py, "-m", "dfl.grid", step["grid"]]
        if kind != "grid":
            cmd += ["--runner", GRID_RUNNER[kind]]
        if seeds:
            cmd += ["--seeds", *map(str, seeds)]
        if only:
            cmd += ["--only", *only]
        if shard:
            cmd += ["--shard", shard]
        return [cmd]
    if kind == "configs":
        return [[*py, "-m", "dfl.emulation.run", "--config", c, "--quiet", f"seed={s}", *overrides]
                for c in step["configs"] for s in sd]
    if kind == "centralized":
        return [[*py, "-m", "dfl.baselines.centralized", "--config", step["config"], "--quiet", f"seed={s}",
                 *overrides] for s in sd]
    if kind == "inversion":
        return [[*py, "-m", "dfl.privacy.inversion", f"seed={s}", *overrides] for s in sd]
    if kind == "shadow":
        return [[*py, "-m", "dfl.privacy.shadow", "--prefix", step["prefix"], *step.get("args", [])]]
    if kind == "fedlora":
        mod = FEDLORA_RUNNERS[step.get("runner", "peft")]
        if "grid" in step:
            return [[*py, "-m", mod, "--grid", _grid_for(step, seeds, materialize)]]
        return [[*py, "-m", mod, "--config", step["config"], *overrides]]
    if kind == "fedlora_deploy":  # the deployed run, then its emulated twin (bit-identity check in analysis)
        return [[*py, "-m", "dfl.deploy.local", "--config", step["config"], "--replicas", "3", "--timeout",
                 str(step.get("timeout", 21600)), *overrides],
                [*py, "-m", "dfl.fedlora.run_flat", "--config", step["config"], *overrides]]
    if kind == "deploy":
        if step["driver"] in ("e0", "e11"):
            return [[*py, "-m", "dfl.deploy.experiments", step["driver"], "--seeds", *map(str, sd)]]
        trials = len(seeds) if seeds else int(step.get("trials", 5))
        return [[*py, "-m", "dfl.deploy.experiments", "e5", "--trials", str(trials),
                 "--modes", *step.get("modes", ["plain", "secagg"])]]
    if kind == "deploy_chaos":
        return [[*py, "-m", "dfl.deploy.local", "--config", step["config"], "--replicas", "3",
                 "--scenario", sc, f"name={exp.lower()}_{variant}_{Path(sc).stem}", *step.get("overrides", []),
                 *overrides] for sc in step["scenarios"]]
    if kind == "secagg_bench":
        return [[*py, "-m", "dfl.secagg.bench", *step["args"], "--n", *map(str, step["ns"])]]
    if kind == "swim_sim":
        return [[*py, "-m", "dfl.gossip.swim_sim", "--config", step["config"], "--workers",
                 str(step.get("workers", 1))]]
    if kind == "raft_sim":
        return [[*py, "-m", "dfl.raft.sim", "--seeds", str(step["sim_seeds"]), "--nodes", str(step.get("nodes", 3)),
                 "--workers", str(step.get("workers", 1))]]
    raise AssertionError(kind)


def step_sbatch(step: dict[str, Any], exp: str, variant: str, hardware: str, seeds: list[int] | None,
                default_seeds: list[int], only: list[str] | None, overrides: list[str],
                shards: int | None) -> list[str]:
    """Shell lines that submit the step to SLURM."""
    kind = step["kind"]
    hw = step.get("hardware", hardware)
    gres = ["--gres=gpu:1"] if hw == "gpu" else []
    job = f"--job-name={exp.lower()}"
    n_shards = shards or SHARDS[hw]
    S = SBATCH_SCRIPTS
    lines: list[str] = []
    if kind in GRID_RUNNER:
        n = max(1, min(n_shards, len(step_runs(step, seeds, default_seeds, only))))
        extra = step_commands(step, exp, variant, seeds, default_seeds, only, overrides, None, True)[0][4:]
        lines.append(shlex.join(["sbatch", f"--array=0-{n - 1}", job, *gres, f"{S}/array_grid.sbatch",
                                 step["grid"], *extra]))
        return lines
    if kind == "fedlora_deploy":
        lines.append(f"python -m dfl.fedlora.run_flat --config {step['config']} --prefetch   # on the LOGIN node "
                     "(HF_HOME set), compute nodes are offline")
        lines.append(shlex.join(["sbatch", "--export=ALL,E10_MODE=deploy", job, f"{S}/e10_gpu.sbatch", step["config"],
                                 *overrides]))
        return lines
    if kind == "fedlora":
        mod = FEDLORA_RUNNERS[step.get("runner", "peft")]
        if "grid" in step:
            grid = _grid_for(step, seeds, materialize=True)
            lines.append(f"python -m {mod} --grid {grid} --prefetch   # on the LOGIN node (HF_HOME set), "
                         "compute nodes are offline")
            n = len(step_runs(step, seeds, default_seeds, only))
            lines.append(shlex.join(["sbatch", f"--array=0-{n - 1}%{n_shards}", job, f"{S}/e10_gpu.sbatch", grid]))
        else:
            cmd = step_commands(step, exp, variant, seeds, default_seeds, only, overrides, slurm=True)[0]
            lines.append(shlex.join(["sbatch", job, *gres, "--wrap", shlex.join(cmd)]))
        return lines
    if kind == "secagg_bench":
        ns = " ".join(map(str, step["ns"]))
        lines.append(f"NS={shlex.quote(ns)} " + shlex.join(
            ["sbatch", f"--array=0-{len(step['ns']) - 1}", job, f"{S}/bench.sbatch", *step["args"]]))
        return lines
    if kind == "raft_sim":
        lines.append(f"TOTAL={step['sim_seeds']} NODES={step.get('nodes', 3)} " + shlex.join(
            ["sbatch", f"--array=0-{n_shards - 1}", job, f"{S}/raft_sim.sbatch"]))
        return lines
    if kind == "deploy_chaos":
        for sc in step["scenarios"]:
            ov = " ".join([f"name={exp.lower()}_{variant}_{Path(sc).stem}", *step.get("overrides", []), *overrides])
            env = f"CONFIG={shlex.quote(step['config'])} SCENARIO={shlex.quote(sc)} OVERRIDES={shlex.quote(ov)}"
            nodes = f" --nodes={step['nodes']}" if "nodes" in step else ""
            tm = f" --time={step['time']}" if "time" in step else ""
            lines.append(f"{env} sbatch{nodes}{tm} {job} {S}/deploy.sbatch")
        return lines
    # everything else: one job per command
    cpu = ["--cpus-per-task=16", "--time=24:00:00"] if kind in ("deploy", "swim_sim") else []
    # the shadow attack reads the grid's final models: start it once every earlier job of this name is done
    dep = ["--dependency=singleton"] if kind == "shadow" else []
    for cmd in step_commands(step, exp, variant, seeds, default_seeds, only, overrides, slurm=True):
        lines.append(shlex.join(["sbatch", job, *gres, *cpu, *dep, "--wrap", shlex.join(cmd)]))
    return lines


# --------------------------------------------------------------------------------- planning
@dataclass
class Plan:
    exp: str
    variant: str
    title: str
    hardware: str
    steps: list[dict[str, Any]]
    runs: list[list[str]] = field(default_factory=list)  # per step: run labels
    analysis: list[list[str]] = field(default_factory=list)  # argv per analysis script

    @property
    def n_runs(self) -> int:
        return sum(len(r) for r in self.runs)


def build_plan(reg: dict[str, Any], exp_id: str, variant: str | None = None, seeds: list[int] | None = None,
               only: list[str] | None = None) -> Plan:
    exp, vname, var = resolve(reg, exp_id, variant)
    default_seeds = list(reg.get("seeds", [0, 1, 2]))
    plan = Plan(exp, vname, reg["experiments"][exp]["title"], var.get("hardware", "cpu"), var["steps"])
    plan.runs = [step_runs(st, seeds, default_seeds, only) for st in var["steps"]]
    plan.analysis = [["analysis/" + Path(a["script"]).name, *a.get("args", [])] for a in var.get("analysis", [])]
    return plan


def _check_overrides(plan: Plan, overrides: list[str]) -> None:
    if overrides and any(st["kind"] in ("grid", "gossip", "unlearning", "fedlora") and "grid" in st
                         for st in plan.steps):
        raise SystemExit("key=value overrides apply to single-config runs only; edit the grid file instead")


def describe(plan: Plan, reg: dict[str, Any], seeds: list[int] | None, only: list[str] | None,
             overrides: list[str], limit: int = 12) -> str:
    default_seeds = list(reg.get("seeds", [0, 1, 2]))
    out = [f"{plan.exp} [{plan.variant}] {plan.title}  (hardware: {plan.hardware})"]
    for i, (st, runs) in enumerate(zip(plan.steps, plan.runs, strict=True), 1):
        out.append(f"  step {i}: {st['kind']}  {len(runs)} run(s)")
        for r in runs[:limit]:
            out.append(f"      {r}")
        if len(runs) > limit:
            out.append(f"      ... and {len(runs) - limit} more")
        for cmd in step_commands(st, plan.exp, plan.variant, seeds, default_seeds, only, overrides)[:3]:
            out.append("    $ python " + shlex.join(cmd[2:]))
    for a in plan.analysis:
        out.append("  then: python " + shlex.join(a))
    out.append(f"  total: {plan.n_runs} run(s)")
    return "\n".join(out)


def slurm_script(plan: Plan, reg: dict[str, Any], seeds: list[int] | None, only: list[str] | None,
                 overrides: list[str], shards: int | None) -> str:
    default_seeds = list(reg.get("seeds", [0, 1, 2]))
    lines = [f"# {plan.exp} [{plan.variant}]: {plan.title}", "# run from the repo root on the shared filesystem"]
    for st in plan.steps:
        lines += step_sbatch(st, plan.exp, plan.variant, plan.hardware, seeds, default_seeds, only, overrides,
                             shards)
    for a in plan.analysis:
        lines.append("# when all jobs have finished:  python " + shlex.join(a))
    return "\n".join(lines) + "\n"


def run_local(plan: Plan, reg: dict[str, Any], seeds: list[int] | None, only: list[str] | None,
              overrides: list[str], shard: str | None, no_plot: bool) -> int:
    default_seeds = list(reg.get("seeds", [0, 1, 2]))
    failed = 0
    for i, st in enumerate(plan.steps, 1):
        for cmd in step_commands(st, plan.exp, plan.variant, seeds, default_seeds, only, overrides, shard,
                                 materialize=True):
            print(f"=== {plan.exp} step {i}/{len(plan.steps)}: python {shlex.join(cmd[2:])}", flush=True)
            failed += subprocess.run(cmd, cwd=ROOT).returncode != 0
    if not no_plot and not shard:
        for a in plan.analysis:
            print(f"=== analysis: {shlex.join(a)}", flush=True)
            failed += subprocess.run([sys.executable, *a], cwd=ROOT).returncode != 0
    return failed


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("experiment", nargs="?", help="experiment ID from experiments/registry.yaml, e.g. E1")
    ap.add_argument("--variant", help="mnist | cifar | femnist | ... (default: the registry's default variant)")
    ap.add_argument("--seeds", type=int, nargs="+", help="override the seeds (grids: their own seeds otherwise)")
    ap.add_argument("--backend", choices=["local", "slurm"], default="local")
    ap.add_argument("--dry-run", action="store_true", help="list the runs (and, for slurm, the commands) only")
    ap.add_argument("--only", nargs="*", help="grids: keep runs whose name contains one of these strings")
    ap.add_argument("--shard", help="local backend, grids: run only shard i/n")
    ap.add_argument("--shards", type=int, help="slurm backend: grid array size (default 2 on gpu, 8 on cpu)")
    ap.add_argument("--out", help="slurm backend: also write the sbatch commands to this file")
    ap.add_argument("--no-plot", action="store_true", help="skip the analysis scripts")
    ap.add_argument("--list", action="store_true", help="list experiments, variants and run counts")
    ap.add_argument("overrides", nargs="*", help="key=value, for single-config runs")
    a = ap.parse_args(argv)
    reg = load_registry()

    if a.list or not a.experiment:
        for eid, exp in reg["experiments"].items():
            print(f"{eid:<5} {exp['title']}")
            for vname in exp["variants"]:
                p = build_plan(reg, eid, vname)
                mark = " (default)" if exp["variants"][vname].get("default") else ""
                print(f"        {vname:<14}{mark:<10} {p.n_runs:>5} runs  [{p.hardware}]")
        return

    plan = build_plan(reg, a.experiment, a.variant, a.seeds, a.only)
    _check_overrides(plan, a.overrides)
    if a.dry_run:
        print(describe(plan, reg, a.seeds, a.only, a.overrides))
        if a.backend == "slurm":
            print("\n# sbatch commands:\n" + slurm_script(plan, reg, a.seeds, a.only, a.overrides, a.shards), end="")
        return
    if a.backend == "slurm":
        script = slurm_script(plan, reg, a.seeds, a.only, a.overrides, a.shards)
        print(script, end="")
        if a.out:
            Path(a.out).write_text(script, encoding="utf-8")
            print(f"# written to {a.out}")
        return
    failed = run_local(plan, reg, a.seeds, a.only, a.overrides, a.shard, a.no_plot)
    if failed:
        raise SystemExit(f"{failed} command(s) failed")


if __name__ == "__main__":
    main(sys.argv[1:])
