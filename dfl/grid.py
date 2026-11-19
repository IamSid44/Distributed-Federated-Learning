"""Run a grid of emulation experiments from one YAML file, skipping runs that already finished.

    python -m dfl.grid experiments/e8/grid.yaml [--dry-run] [--list] [--shard i/n] [--seeds 0 1 2]
        [--runner emulation|gossip|unlearning] [--only S ...] [--claim [--claim-ttl 43200]]

Grid file:
    base: ../spec_base.yaml          # config the grid starts from
    name: e8                         # run names become e8_<axis values>
    isolate: false                   # optional: true runs every entry in a fresh subprocess (memory is freed)
    runner: gossip                   # optional default for --runner (also accepted: dfl.gossip.run, ...)
    seeds: [0]
    fixed: {clients.n: 20, ...}      # dotted overrides applied to every run
    axes:                            # every combination of one entry per axis
      split:   {iid: {split.kind: iid}, dir0.5: {split.kind: dirichlet, split.alpha: 0.5}}
      defense: {fedavg: {aggregation.aggregator: fedavg}, median: {...}}
    extra:                           # single runs added to the product (e.g. no-attack baselines)
      - {split: iid, defense: fedavg, attack: none}
    extra_axes:                      # axis values used only by `extra` runs
      defense: {none: {aggregation.aggregator: fedavg}}

An axis value maps to a dict of dotted overrides; a value of `null` means "no overrides".
A run is skipped when runs/ already holds a finished run with the same name and seed, so an
interrupted grid resumes where it stopped.

--list prints every run with its index and whether it is done. --shard i/n keeps runs i, i+n, i+2n, ...
of that fixed order (the partition is over all runs, finished or not, so shards never shift as runs
complete); n shards together cover every run exactly once, which is how a SLURM array (one task per
shard, scripts/slurm/array_grid.sbatch) splits a grid. --seeds replaces the grid file's seeds.
--runner picks what executes one run: the federation emulator (default), a gossip run (dfl.gossip.run)
or an unlearning comparison (dfl.unlearning, E12); all three share this file format. Precedence:
--runner, then the grid file's `runner:` key (a runner name, or for back-compatibility a module
path: dfl.emulation.run / dfl.gossip.run / dfl.unlearning map to those names; any other module is
called as main(["--config", base, "--quiet", "name=..", "seed=..", *overrides])), then emulation.

--claim (opt-in) lets several processes or machines work through one grid on a shared runs/: a run
is claimed by creating runs/_claims/<name>_s<seed>.json exclusively ({host, pid, t}) before it
starts, and released when it ends (success or failure). A claim is stale, and is taken over, when
its pid is dead on this same host or it is older than --claim-ttl seconds (default 12 h; a run on
another host is only presumed dead after that). Works together with --shard (claims then only
guard against a shard submitted twice). Without --claim nothing is written there.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import itertools
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

from dfl.emulation import run as emu_run
from dfl.runs import RUNS_ROOT


def _flatten(prefix: str, value) -> list[str]:
    return [f"{prefix}={json.dumps(value)}"]  # JSON is valid YAML, and one line


def overrides_of(d: dict | None) -> list[str]:
    out = []
    for k, v in (d or {}).items():
        out += _flatten(k, v)
    return out


def finished(name: str, seed: int) -> bool:
    for d in RUNS_ROOT.glob(f"*_{name}_*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if cfg.get("name") == name and int(cfg.get("seed", -1)) == seed:
            return True
    return False


def expand(grid: dict) -> list[tuple[str, list[str]]]:
    axes: dict[str, dict] = grid["axes"]
    names = list(axes)
    product = itertools.product(*(list(axes[a]) for a in names))
    combos = [dict(zip(names, vals, strict=True)) for vals in product]
    combos += [dict(e) for e in grid.get("extra", [])]
    seen, out = set(), []
    for combo in combos:
        key = tuple(combo[a] for a in names)
        if key in seen:
            continue
        seen.add(key)
        name = "_".join([grid["name"], *[str(combo[a]) for a in names]])
        ov = overrides_of(grid.get("fixed"))
        for a in names:
            ov += overrides_of(axes[a].get(combo[a], grid.get("extra_axes", {}).get(a, {}).get(combo[a])))
        out.append((name, ov))
    return out


def all_runs(grid: dict, seeds: list[int] | None = None) -> list[tuple[str, list[str], int]]:
    """Every (name, overrides, seed) of the grid in the fixed order sharding and --list use."""
    seeds = grid.get("seeds", [0]) if seeds is None else seeds
    return [(n, ov, s) for n, ov in expand(grid) for s in seeds]


RUNNERS = ("emulation", "gossip", "unlearning")
MODULE_RUNNERS = {"dfl.emulation.run": "emulation", "dfl.gossip.run": "gossip", "dfl.unlearning": "unlearning"}
CLAIMS = RUNS_ROOT / "_claims"
CLAIM_TTL_S = 12 * 3600.0


def resolve_runner(cli: str | None, grid: dict) -> str:
    """--runner, else the grid's `runner:` key (name or module path), else emulation."""
    r = cli or grid.get("runner") or "emulation"
    return MODULE_RUNNERS.get(r, r)


def run_one(runner: str, base: str, name: str, seed: int, ov: list[str]) -> None:
    """Execute one grid entry with the chosen runner (a RUNNERS name or a module path)."""
    if runner not in RUNNERS:  # back-compat: a module whose main(argv) takes --config and overrides
        importlib.import_module(runner).main(["--config", base, "--quiet", f"name={name}", f"seed={seed}", *ov])
    elif runner == "emulation":
        emu_run.main(["--config", base, "--quiet", f"name={name}", f"seed={seed}", *ov])
    elif runner == "gossip":
        from dfl.config import load_config
        from dfl.gossip.run import run_one as gossip_run

        gossip_run(load_config(base, [f"name={name}", f"seed={seed}", *ov]), quiet=True)
    else:
        from dfl.unlearning import run_seed

        run_seed(seed, [f"name={name}", *ov], base=base)


def release_gpu_cache() -> None:
    """Hand the caching allocator's memory back after a run. A long-lived worker otherwise keeps the
    peak of its largest run (E9 with 500 clients per round: ~19 GB) while it runs small ones, and other
    processes sharing the GPU run out of memory."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001  (no GPU or no torch: nothing to release)
        pass


RESERVE_TTL_S = 900.0


def _reserved(path: str | None) -> bool:
    """A higher-priority job (an E10 lane) holds the GPU's reservation file: it is about to load a model."""
    if not path:
        return False
    try:
        return time.time() - os.stat(path).st_mtime < RESERVE_TTL_S  # a stale file (crashed lane) is ignored
    except OSError:
        return False


def wait_for_gpu_memory(min_free_gb: float, poll_s: float = 30.0, max_wait_s: float = 4 * 3600.0,
                        yield_file: str | None = None) -> float:
    """Block until the visible GPU has min_free_gb free (DFL_GPU_MIN_FREE_GB), so a worker on a shared
    GPU waits instead of starting a run that would die of CUDA OOM, and while `yield_file` (DFL_GPU_YIELD_FILE)
    is fresh, so a big job that reserved the GPU gets the memory first. Returns the seconds waited; gives up
    (and lets the run try) after max_wait_s."""
    if min_free_gb <= 0 and not yield_file:
        return 0.0
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0
        t0 = time.monotonic()
        while time.monotonic() - t0 < max_wait_s:
            free, _ = torch.cuda.mem_get_info()
            if free / 1e9 >= min_free_gb and not _reserved(yield_file):
                break
            time.sleep(poll_s)
        return time.monotonic() - t0
    except Exception:  # noqa: BLE001
        return 0.0


def run_isolated(runner: str, base: str, name: str, seed: int, ov: list[str]) -> None:
    """run_one in a fresh interpreter (grid key `isolate: true`): its memory (a GPU model) is freed."""
    job = json.dumps({"runner": runner, "base": base, "name": name, "seed": seed, "ov": ov})
    subprocess.run([sys.executable, "-u", "-m", "dfl.grid", "_one", job], check=True)


# ---------------------------------------------------------------- claims (--claim)
def _pid_alive(pid: int) -> bool:
    from dfl.deploy.agent import pid_alive

    return pid_alive(pid)


def claim_path(name: str, seed: int, root: Path | None = None) -> Path:
    return (root or CLAIMS) / f"{name}_s{seed}.json"


def read_claim(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_stale(c: dict | None, ttl: float = CLAIM_TTL_S, now: float | None = None) -> bool:
    """Unreadable, older than ttl, or its pid is dead on this host."""
    if not c:
        return True
    now = time.time() if now is None else now
    if now - float(c.get("t", 0.0)) > ttl:
        return True
    return c.get("host") == socket.gethostname() and not _pid_alive(int(c.get("pid", -1)))


def try_claim(name: str, seed: int, ttl: float = CLAIM_TTL_S, root: Path | None = None) -> Path | None:
    """Claim (name, seed); None when another live process holds it. A stale claim is taken over."""
    path = claim_path(name, seed, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "t": time.time()})
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            old = read_claim(path)
            if not is_stale(old, ttl):
                return None
            if read_claim(path) == old:  # still the stale one: break it (a narrow race may run a run twice)
                with contextlib.suppress(FileNotFoundError):
                    path.unlink()
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(body)
        return path
    return None


def release(path: Path | None) -> None:
    if path is not None:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()


def parse_shard(spec: str) -> tuple[int, int]:
    i, _, n = spec.partition("/")
    if not n.isdigit() or not i.isdigit() or int(n) < 1 or int(i) >= int(n):
        raise ValueError(f"--shard must look like i/n with 0 <= i < n, got {spec!r}")
    return int(i), int(n)


def shard_runs(runs: list, i: int, n: int) -> list:
    """Shard i of n: every n-th run starting at i. The n shards partition `runs`."""
    return runs[i::n]


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["_one"]:  # child of run_isolated
        job = json.loads(argv[1])
        run_one(job["runner"], job["base"], job["name"], int(job["seed"]), list(job["ov"]))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true", help="print every run (index, name, seed, done/todo) and exit")
    ap.add_argument("--shard", help="i/n: run only shard i of n (SLURM_ARRAY_TASK_ID / SLURM_ARRAY_TASK_COUNT)")
    ap.add_argument("--seeds", type=int, nargs="+", help="replace the grid file's seeds")
    ap.add_argument("--runner", choices=RUNNERS, default=None, help="default: the grid's runner: key, else emulation")
    ap.add_argument("--only", nargs="*", help="keep only runs whose name contains one of these strings")
    ap.add_argument("--claim", action="store_true", help="claim each run in runs/_claims/ (several workers)")
    ap.add_argument("--claim-ttl", type=float, default=CLAIM_TTL_S, help="seconds after which a claim is stale")
    a = ap.parse_args(argv)
    path = Path(a.grid)
    grid = yaml.safe_load(path.read_text())
    base = str((path.parent / grid["base"]).resolve())
    runner = resolve_runner(a.runner, grid)
    runs = all_runs(grid, a.seeds)
    if a.only:
        runs = [r for r in runs if any(o in r[0] for o in a.only)]
    indexed = list(enumerate(runs))
    if a.shard:
        i, n = parse_shard(a.shard)
        indexed = shard_runs(indexed, i, n)
    if a.list:
        for idx, (name, _, seed) in indexed:
            state = "done" if finished(name, seed) else "todo"
            c = read_claim(claim_path(name, seed)) if state == "todo" and a.claim else None
            if c and not is_stale(c, a.claim_ttl):
                state = f"claimed by {c.get('host')}:{c.get('pid')}"
            print(f"{idx}	{name}	seed={seed}	{state}")
        return
    todo = [(n, ov, s) for _, (n, ov, s) in indexed if not finished(n, s)]
    print(f"{len(indexed)} runs in grid{f' shard {a.shard}' if a.shard else ''}, {len(todo)} still to do", flush=True)
    failures = []
    for i, (name, ov, seed) in enumerate(todo, 1):
        if a.dry_run:
            print(f"[{i}/{len(todo)}] {name} seed={seed}", flush=True)
            print("   ", " ".join(ov))
            continue
        claim = None
        if a.claim:
            claim = try_claim(name, seed, a.claim_ttl)
            if claim is None or finished(name, seed):  # another worker has it, or just finished it
                release(claim)
                print(f"[{i}/{len(todo)}] {name} seed={seed}: claimed elsewhere, skipped", flush=True)
                continue
        waited = wait_for_gpu_memory(float(os.environ.get("DFL_GPU_MIN_FREE_GB", "0")),
                                     yield_file=os.environ.get("DFL_GPU_YIELD_FILE") or None)
        print(f"[{i}/{len(todo)}] {name} seed={seed}" + (f" (waited {waited:.0f}s for GPU memory)" if waited > 1
                                                          else ""), flush=True)
        try:
            (run_isolated if grid.get("isolate") else run_one)(runner, base, name, seed, ov)
        except Exception:  # one broken run must not take the rest of the grid down
            import traceback

            traceback.print_exc()
            failures.append(f"{name} seed={seed}")
            print(f"   FAILED: {name} seed={seed} (continuing)", flush=True)
        finally:
            release(claim)
            release_gpu_cache()
    if failures:
        print(f"{len(failures)} run(s) failed: {failures}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
