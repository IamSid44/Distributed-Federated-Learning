"""Five-act live demonstration driver. The .ps1 / .sh wrappers next to this file only pick the venv
Python and call it, so Windows and POSIX behave identically.

    python scripts/demo/demo.py act1|act2|act3|act4|act5|all   [options]
    python scripts/demo/demo.py record  actN                   # headless run + saved backup (runs/_demo/backup/)
    python scripts/demo/demo.py replay  actN [--speed 5]       # backup into the dashboard (no cluster needed)

Each act: start the dashboard (ingest port) -> launch the run with DFL_OBS_ADDR pointing at it -> inject
the act's chaos scenario -> post-run checkers (dfl.checkers.post) -> one verdict banner, green or red.
Acts 1 to 3 and 5 are real deployments (separate processes over gRPC, Raft replicas, chaos proxies);
act 4 is the emulation (no Raft, so no dashboard by default, the output is a table).

Sizes: --profile laptop (default) or cluster, and every size can be set by flag or environment variable
(DEMO_ROUNDS, DEMO_CLIENTS, DEMO_REPLICAS, DEMO_SEED, DEMO_PROFILE, DEMO_DASH_PORT, DEMO_OBS_PORT,
DEMO_NO_PAUSE=1, DEMO_NO_BROWSER=1, DEMO_NO_DASHBOARD=1, DEMO_EXTRA="key=value ...", DEMO_GROUPS="1,5",
DEMO_DEFENSES="median trimmed"). Ctrl+C stops the run, the agents and the dashboard.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
DEMO = ROOT / "runs" / "_demo"
BACKUP = DEMO / "backup"
CFG = ROOT / "experiments" / "demo"
CHAOS = ROOT / "experiments" / "chaos"
WIN = os.name == "nt"

# (rounds, clients) per act and profile. "cluster" is the same code with bigger numbers, still on this
# machine's loopback; for real nodes use scripts/slurm/deploy.sbatch with the same scenario files.
SIZES = {
    "laptop": {"act1": (5, 5), "act2": (6, 5), "act3": (5, 6), "act4": (10, 20), "act5": (8, 6)},
    "cluster": {"act1": (20, 10), "act2": (30, 20), "act3": (20, 20), "act4": (30, 100), "act5": (40, 20)},
}
TITLES = {
    "act1": "Act 1: emulation and deployment give the same model",
    "act2": "Act 2: kill the leader in every phase, lose no round",
    "act3": "Act 3: SecAgg+ with a dropout and a leader kill during unmasking",
    "act4": "Act 4: Byzantine clients versus group size (robustness vs privacy)",
    "act5": "Act 5: mixed chaos on three hosts",
}

# ---------------------------------------------------------------- console helpers
if WIN:
    os.system("")  # turns on ANSI escape handling in the Windows console
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if COLOR else text


green, red, yellow, dim, bold = (lambda t: c(t, "32;1"), lambda t: c(t, "31;1"), lambda t: c(t, "33"),
                                 lambda t: c(t, "2"), lambda t: c(t, "1"))


def say(msg: str = "") -> None:
    print(msg, flush=True)


def banner(text: str, paint=bold) -> None:
    line = "=" * 78
    say(paint(line))
    say(paint(f"  {text}"))
    say(paint(line))


def strip(text: str) -> str:
    return re.sub(r"\033\[[0-9;]*m", "", text)


class Interrupted(Exception):
    pass


# ---------------------------------------------------------------- processes
def kill_tree(p: subprocess.Popen) -> None:
    if p.poll() is not None:
        return
    try:
        if WIN:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        else:
            import signal

            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except (OSError, ProcessLookupError):
        p.kill()


def popen_detached(cmd: list[str], log: Path, env: dict | None = None) -> subprocess.Popen:
    """A background child in its own process group, so Ctrl+C reaches us first and we stop it ourselves."""
    log.parent.mkdir(parents=True, exist_ok=True)
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
    with log.open("ab") as out:
        return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, **kw)


def stream(cmd: list[str], env: dict, log: Path | None = None, patience: float = 120.0) -> tuple[int, str]:
    """Run `cmd` in the foreground, echo and log its output, return (exit code, full output).
    Ctrl+C is delivered to the child as well (same console); give it `patience` s to stop its own tree."""
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", bufsize=1)
    lines: list[str] = []
    fh = log.open("a", encoding="utf-8") if log else None
    try:
        try:
            assert p.stdout is not None
            for line in p.stdout:
                lines.append(line)
                print(line, end="", flush=True)
                if fh:
                    fh.write(line)
        except KeyboardInterrupt:
            say(yellow("Ctrl+C: waiting for the run to stop its processes ..."))
            try:
                p.wait(timeout=patience)
            except subprocess.TimeoutExpired:
                pass
            raise Interrupted from None
        return p.wait(), "".join(lines)
    finally:
        kill_tree(p)
        if fh:
            fh.close()


def free_port(start: int) -> int:
    for port in range(start, start + 200):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free port near {start}")


def http_json(url: str, timeout: float = 3.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


# ---------------------------------------------------------------- run directory reading
def jsonl(path: Path) -> list[dict]:
    out = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except OSError:
        pass
    return out


def story(run_dir: Path, limit: int = 45) -> str:
    """What happened, in time order: chaos injections, leader changes, failpoints, takeovers, client deaths."""
    rows: list[tuple[float, str]] = []
    for f in sorted(run_dir.glob("coordinator_events*.jsonl")):
        for e in jsonl(f):
            ev = e.get("event")
            t = e.get("t", 0.0)
            if ev == "became_leader":
                rows.append((t, f"{e['node']} became LEADER of term {e['term']} (log has {e.get('committed')} commits)"))
            elif ev == "failpoint":
                rows.append((t, f"{e['node']} hit failpoint '{e.get('point')}' in round {e.get('round_id')}: exits"))
            elif ev == "resume_round":
                rows.append((t, f"{e['node']} took over round {e.get('round_id')} in phase {e.get('phase')} "
                                f"({e.get('accepted')} updates already accepted)"))
            elif ev == "group_failed":
                rows.append((t, f"{e['node']} group {e.get('group')} failed in round {e.get('round_id')}: {e.get('error')}"))
            elif ev == "finished":
                rows.append((t, f"{e['node']} finished after {e.get('committed')} committed rounds"))
    for e in jsonl(run_dir / "chaos.jsonl"):
        if e.get("phase") in ("start", "inject") and e.get("action") != "heal" and e.get("t"):
            tgt = ",".join(e.get("procs") or []) or str(e.get("target"))
            sel = e.get("selector") or e.get("target")
            dur = f", for {e['for_s']} s" if e.get("for_s") else ""
            rows.append((e["t"], f"CHAOS {e.get('action')} {sel} -> {tgt} (while round {e.get('round')} is open{dur})"))
    for f in sorted((run_dir / "state" / "clients").glob("*.jsonl")):
        for e in jsonl(f):
            if e.get("kind") in ("crash_after_share", "reveal_refused"):
                rows.append((e.get("t", 0.0), f"{e.get('client_id', f.stem)} {e['kind']} (round {e.get('round_id')})"))
    rows = [r for r in rows if r[0]]
    if not rows:
        return "  (no events found)"
    rows.sort()
    t0 = rows[0][0]
    out = [f"  +{t - t0:6.1f}s  {msg}" for t, msg in rows]
    if len(out) > limit:
        out = out[: limit // 2] + [f"  ... {len(out) - limit} more ..."] + out[-(limit - limit // 2):]
    return "\n".join(out)


def run_meta(run_dir: Path) -> dict:
    try:
        return json.loads((run_dir / "meta.json").read_text())
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------- the demo object
class Demo:
    def __init__(self, act: str, a: argparse.Namespace):
        self.act, self.a = act, a
        rounds, clients = SIZES[a.profile][act]
        self.rounds = a.rounds or rounds
        self.clients = a.clients or clients
        self.k = a.k or (max(1, self.clients // 2) if act == "act4" else min(self.clients, max(3, self.clients // 2)))
        self.replicas = a.replicas
        self.work = DEMO / act
        self.work.mkdir(parents=True, exist_ok=True)
        self.dash: subprocess.Popen | None = None
        self.dash_url = ""
        self.obs_addr = ""
        self.report: list[str] = []
        self.run_dirs: list[Path] = []

    # ---- output that is also saved for the backup
    def out(self, text: str = "") -> None:
        say(text)
        self.report.append(strip(text))

    def overrides(self, name: str) -> list[str]:
        ov = [f"name={name}", f"seed={self.a.seed}", f"rounds={self.rounds}", f"clients.n={self.clients}",
              f"round.min_participants={self.k}"]
        return ov + self.a.extra

    def pause(self, msg: str) -> None:
        if self.a.no_pause or not sys.stdin.isatty():
            say(dim(f"[{msg}]"))
            return
        try:
            input(bold(f"\n>> {msg}  [ENTER] "))
        except EOFError:
            pass

    # ---- dashboard
    def start_dashboard(self, config: Path, replicas: int | None, limits: list[str] | None = None) -> None:
        if self.a.no_dashboard:
            return
        dp, op = free_port(self.a.dash_port), 0
        op = free_port(self.a.obs_port if self.a.obs_port != dp else dp + 1)
        cmd = [PY, "-u", "-m", "dfl.obs.dashboard", "--listen", f"127.0.0.1:{dp}", "--ingest", f"127.0.0.1:{op}",
               "--config", str(config), "--k", str(self.k)]
        if replicas:
            cmd += ["--replicas", str(replicas)]
        for lim in limits or []:
            cmd += ["--limit", lim]
        self.dash = popen_detached(cmd, self.work / "dashboard.log")
        self.dash_url, self.obs_addr = f"http://127.0.0.1:{dp}/", f"127.0.0.1:{op}"
        for _ in range(100):
            if self.dash.poll() is not None:
                raise RuntimeError(f"dashboard exited early, see {self.work / 'dashboard.log'}")
            if http_json(self.dash_url + "healthz", 1.0):
                break
            time.sleep(0.3)
        else:
            raise RuntimeError(f"dashboard did not come up, see {self.work / 'dashboard.log'}")
        say(f"dashboard: {bold(self.dash_url)}   (ingest {self.obs_addr}, log {self.work / 'dashboard.log'})")
        if not self.a.no_browser:
            webbrowser.open(self.dash_url)

    def stop_dashboard(self) -> None:
        if self.dash is not None:
            kill_tree(self.dash)
            self.dash = None

    def env(self, push: bool = True) -> dict:
        e = dict(os.environ, PYTHONUNBUFFERED="1")
        e.pop("DFL_OBS_ADDR", None)
        if push and self.obs_addr:
            e["DFL_OBS_ADDR"] = self.obs_addr
        return e

    # ---- runs
    def deploy(self, config: Path, name: str, scenario: Path | None = None, hosts: int = 1,
               restart_after: float = 3.0) -> Path | None:
        cmd = [PY, "-u", "-m", "dfl.deploy.local", "--config", str(config), "--replicas", str(self.replicas),
               "--restart-after", str(restart_after), "--timeout", str(self.a.timeout), "--hosts", str(hosts)]
        if scenario:
            cmd += ["--scenario", str(scenario)]
        cmd += self.overrides(name)
        say(dim("$ " + " ".join(cmd[1:])))
        code, text = stream(cmd, self.env(), self.work / f"{name}.log")
        m = re.findall(r"run dir: (.+)", text)
        if not m:
            say(red(f"no run directory reported (exit {code}); log: {self.work / f'{name}.log'}"))
            return None
        run_dir = Path(m[-1].strip())
        if code != 0:
            say(yellow(f"launcher exit code {code} (the checkers below decide whether the run is usable)"))
        self.run_dirs.append(run_dir)
        say(f"run dir: {bold(str(run_dir))}")
        return run_dir

    def emulate(self, config: Path, name: str, extra: list[str] | None = None, push: bool = False,
                quiet: bool = True, match_client_threads: bool = False) -> Path | None:
        cmd = [PY, "-u", "-m", "dfl.emulation.run", "--config", str(config)]
        if quiet:
            cmd.append("--quiet")
        cmd += self.overrides(name) + (extra or [])
        say(dim("$ " + " ".join(cmd[1:])))
        env = self.env(push)
        if match_client_threads:
            # Bit-identity depends on the intra-op thread count (conv reductions are split across threads):
            # deployment clients call torch.set_num_threads(cpu // (n + 1)), so the reference must use the same.
            env["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 2) // (self.clients + 1)))
            say(dim(f"(OMP_NUM_THREADS={env['OMP_NUM_THREADS']}: the thread count the deployed clients use)"))
        code, text = stream(cmd, env, self.work / f"{name}.log")
        m = re.findall(r"-> (.+)\s*$", text, re.M)
        if code != 0 or not m:
            say(red(f"emulation run failed (exit {code}); log: {self.work / f'{name}.log'}"))
            return None
        return Path(m[-1].strip())

    # ---- verdict
    def live_board(self) -> dict[str, dict]:
        snap = http_json(self.dash_url + "api/snapshot") if self.dash_url else None
        return (snap or {}).get("checks", {}) or {}

    def verdict(self, run_dir: Path, require: list[str], extra_rows: list[tuple[str, bool, str]] | None = None) -> bool:
        """Post-run checkers on `run_dir`; print the table and the banner. True when everything required is green."""
        say(bold("\nPost-run checkers (python -m dfl.checkers.post):"))
        r = subprocess.run([PY, "-m", "dfl.checkers.post", str(run_dir)], cwd=ROOT, capture_output=True, text=True)
        try:
            checks = json.loads((run_dir / "checks.json").read_text())
        except (OSError, ValueError):
            self.out(red("checkers produced no checks.json:\n" + (r.stdout + r.stderr)[-1500:]))
            return self.banner(False, "checkers did not run")
        ok, bad = True, []
        for name, (status, detail) in checks.items():
            need = name in require
            if status == "FAIL" or (need and status != "pass"):
                paint, ok = red, False
                bad.append(name)
            elif status == "pass":
                paint = green
            else:
                paint = dim
            self.out(f"  {name:<4} {paint(status.upper() if status != 'n/a' else 'n/a ' ):<5} "
                     f"{'*' if need else ' '} {detail}")
        meta = run_meta(run_dir)
        cfg_rounds = int(re.search(r"^rounds: (\d+)", (run_dir / "config.yaml").read_text(), re.M).group(1)) \
            if (run_dir / "config.yaml").exists() else self.rounds
        committed = meta.get("committed")
        rows = [("rounds", committed == cfg_rounds, f"{committed} of {cfg_rounds} rounds committed (none lost)")]
        rows += extra_rows or []
        for name, good, detail in rows:
            self.out(f"  {name:<4} {(green('pass') if good else red('FAIL')):<5} * {detail}")
            if not good:
                ok = False
                bad.append(name)
        live = self.live_board()
        if live:
            self.out(bold("\nLive checkers on the dashboard (L-C*, collected while the run was going):"))
            for name, v in live.items():
                st = v.get("status", "?")
                paint = green if st == "pass" else red if st == "fail" else dim
                self.out(f"  {name:<14} {paint(st):<12} {v.get('detail', '')}")
                if st == "fail":
                    ok = False
                    bad.append(name)
        self.out("")
        self.out("  * = required for this act")
        return self.banner(ok, "ALL CHECKERS GREEN" if ok else "NOT GREEN: " + ", ".join(bad))

    def banner(self, ok: bool, text: str) -> bool:
        paint = green if ok else red
        line = "#" * 78
        self.out(paint(line))
        self.out(paint(f"  {TITLES[self.act].split(':')[0]}: {text}"))
        self.out(paint(line))
        if not ok:
            self.out(yellow("  Something is red. Say so, show the failing evidence in the table, then "
                            f"switch to the recording: scripts/demo/record.* -Replay {self.act[-1]}"))
        return ok

    def finish(self, ok: bool) -> int:
        (DEMO / f"{self.act}_last.json").write_text(json.dumps({
            "act": self.act, "ok": ok, "run_dirs": [str(d) for d in self.run_dirs], "rounds": self.rounds,
            "clients": self.clients, "k": self.k, "replicas": self.replicas, "seed": self.a.seed,
            "finished": time.time(), "report": "\n".join(self.report)}, indent=1), encoding="utf-8")
        for d in self.run_dirs[-1:]:
            say(f"\nrun directory: {bold(str(d))}")
            say(dim(f"replay it any time: python -m dfl.obs.dashboard --replay \"{d}\" --speed 5 --replicas {self.replicas}"))
        if self.dash is not None:
            if self.a.hold > 0:
                say(f"dashboard stays up for {self.a.hold:.0f} s at {self.dash_url} ...")
                time.sleep(self.a.hold)
            else:
                self.pause(f"dashboard still live at {self.dash_url}; ENTER to close it")
        return 0 if ok else 1

    # ---- acts
    def act1(self) -> int:
        cfg = CFG / "plain.yaml"
        banner(f"{TITLES['act1']}  (rounds={self.rounds}, clients={self.clients}, K={self.k}, seed={self.a.seed})")
        self.start_dashboard(cfg, self.replicas)
        self.pause("Talking point: same config, same seed. First the in-process emulation (the reference)")
        emu = self.emulate(cfg, "demo_a1_emulation", push=False, quiet=False, match_client_threads=True)
        if emu is None:
            return 2
        self.pause("Now the same experiment as 3 Raft replicas + 2 blob nodes + clients, every link through a chaos proxy")
        dep = self.deploy(cfg, "demo_a1_deploy")
        if dep is None:
            return 2
        me, md = run_meta(emu), run_meta(dep)
        same = bool(me.get("final_model_sha256")) and me.get("final_model_sha256") == md.get("final_model_sha256")
        self.out(bold("\nFinal model of each mode:"))
        self.out(f"  emulation   sha256 {me.get('final_model_sha256')}  acc {me.get('final_test_acc')}")
        self.out(f"  deployment  sha256 {md.get('final_model_sha256')}  acc {md.get('final_test_acc')}")
        rows = [("hash", same, "emulation and deployment final model hashes are identical" if same
                 else "final model hashes DIFFER")]
        return self.finish(self.verdict(dep, ["C1", "C2", "C3", "C4", "C5", "C6"], rows))

    def act2(self) -> int:
        cfg = CFG / "plain.yaml"
        banner(f"{TITLES['act2']}  (rounds={self.rounds}, clients={self.clients}, K={self.k}, {self.replicas} replicas)")
        self.start_dashboard(cfg, self.replicas, ["leaderless_s=20"])
        self.pause("Talking point: failpoint kills leader in round 1 (after_open), SIGKILL at round 2, "
                   "failpoints in rounds 3 (collecting) and 5 (after_committed). Watch term and leader on the dashboard")
        dep = self.deploy(cfg, "demo_a2_leader", CHAOS / "demo_leader_phases.yaml", restart_after=3.0)
        if dep is None:
            return 2
        self.out(bold("\nWhat happened:"))
        self.out(story(dep))
        return self.finish(self.verdict(dep, ["C1", "C2", "C4"]))

    def act3(self) -> int:
        cfg = CFG / "secagg.yaml"
        banner(f"{TITLES['act3']}  (rounds={self.rounds}, clients={self.clients}, K={self.k})")
        self.start_dashboard(cfg, self.replicas, ["leaderless_s=20"])
        self.pause("Talking point: client 2 dies after sharing keys in round 1; the leader exits right after sending "
                   "the unmask requests; the new leader asks again from committed state")
        dep = self.deploy(cfg, "demo_a3_secagg", CHAOS / "demo_secagg_failover.yaml")
        if dep is None:
            return 2
        self.out(bold("\nWhat happened:"))
        self.out(story(dep))
        ok = self.verdict(dep, ["C1", "C2", "C3", "C4", "C7", "C9"])
        if self.a.secagg_tests:
            say(bold("\nMasked sum = plain sum (C8 is not observable in a deployment, the tests prove it):"))
            t = subprocess.run([PY, "-m", "pytest", "-q", "-x", "tests/test_secagg.py", "tests/test_secagg_plus.py"],
                               cwd=ROOT)
            say((green if t.returncode == 0 else red)(f"  secagg tests exit code {t.returncode}"))
            ok = ok and t.returncode == 0
        return self.finish(ok)

    def act4(self) -> int:
        cfg = CFG / "byz.yaml"
        groups = [int(x) for x in re.split(r"[ ,]+", self.a.groups.strip()) if x]
        defenses = [x for x in re.split(r"[ ,]+", self.a.defenses.strip()) if x]
        rules = {"median": ["aggregation.aggregator=median"],
                 "trimmed": ["aggregation.aggregator=trimmed_mean", "aggregation.params={beta: 0.25}"]}
        banner(f"{TITLES['act4']}  (rounds={self.rounds}, clients={self.clients}, K={self.k}, f=0.2, g in {groups})")
        say(dim("Emulation: no Raft, no processes, so there is no cluster to draw. "
                "The dashboard is off unless you pass --dashboard; it would only show the accuracy curves."))
        if self.a.dashboard:
            self.start_dashboard(cfg, None)
        self.pause("Talking point: 20% of the clients are backdoor attackers (boosted x3). "
                   "FedAvg is hijacked; a robust rule works until the SecAgg group size g hides the attackers")
        plan = [("fedavg", 1, ["aggregation.aggregator=fedavg"])]
        for d in defenses:
            for g in groups:
                plan.append((d, g, rules[d]))
        results = []
        for defense, g, ov in plan:
            label = f"{defense} g={g}"
            t0 = time.monotonic()
            say(bold(f"\n--- {label} ---"))
            gs = [f"aggregation.group_size={0 if g <= 1 else g}"]
            d = self.emulate(cfg, f"demo_a4_{defense}_g{g}", ov + gs, push=bool(self.a.dashboard))
            if d is None:
                return 2
            self.run_dirs.append(d)
            results.append((defense, g, d))
            say(f"{label}: done in {time.monotonic() - t0:.0f} s")
        table, ok, rows = byz_table(results, float(self.a.fraction_attack), self.clients)
        self.out(bold("\nBackdoor attack success rate (ASR) and clean accuracy, last round:"))
        self.out(table)
        for r in rows:
            self.out(f"  {'asr':<4} {(green('pass') if r[1] else red('FAIL')):<5} * {r[2]}")
        self.out("")
        self.out("  (result check, not a Raft invariant: the post-run checkers C1-C9 need a deployment)")
        return self.finish(self.banner(ok, "ASR FLIPS AS PREDICTED" if ok else "NOT GREEN: pattern not reproduced "
                                                                               "(short run? raise --rounds)"))

    def act5(self) -> int:
        cfg = CFG / "plain.yaml"
        banner(f"{TITLES['act5']}  (rounds={self.rounds}, clients={self.clients}, K={self.k}, 3 hosts)")
        self.start_dashboard(cfg, self.replicas, ["leaderless_s=30"])
        self.pause("Talking point: slow links, partition of the leader's node, client crash and restart, frozen "
                   "follower, RST partition. Watch the chaos overlay and the checker board")
        dep = self.deploy(cfg, "demo_a5_mixed", CHAOS / "demo_mixed.yaml", hosts=3, restart_after=3.0)
        if dep is None:
            return 2
        self.out(bold("\nWhat happened:"))
        self.out(story(dep))
        return self.finish(self.verdict(dep, ["C1", "C2", "C4", "C5", "C6"]))


def byz_table(results: list[tuple[str, int, Path]], f: float, n: int) -> tuple[str, bool, list]:
    """Compact table from finished emulation runs; ok when the defense works at g=1 and fails at the largest g."""
    rows = []
    for defense, g, d in results:
        m = jsonl(d / "metrics.jsonl")
        asr = [x["asr"] for x in m if x.get("asr") is not None]
        acc = [x["test_acc"] for x in m if x.get("test_acc") is not None]
        rows.append({"defense": defense, "g": g, "asr": asr[-1] if asr else float("nan"),
                     "acc": acc[-1] if acc else float("nan"),
                     "groups": n if g <= 1 else max(1, n // g), "pois": 1 - (1 - f) ** max(g, 1)})
    head = f"  {'defense':<9}{'g':>3} {'groups':>7} {'poisoned groups (1-(1-f)^g)':>29} {'clean acc':>10} {'ASR':>8}"
    lines = [head, "  " + "-" * (len(head) - 2)]
    for r in rows:
        asr = r["asr"]
        paint = green if asr < 0.2 else red if asr > 0.5 else yellow
        lines.append(f"  {r['defense']:<9}{r['g']:>3} {r['groups']:>7} {r['pois']:>28.0%} {r['acc']:>10.3f} "
                     f"{paint(f'{asr:>8.1%}')}")
    ref = next((r for r in rows if r["defense"] == "fedavg"), None)
    checks = []
    robust = [r for r in rows if r["defense"] != "fedavg"]
    ok = bool(ref and robust)
    if ok:
        gmax = max(r["g"] for r in robust)
        low = [r for r in robust if r["g"] == 1]
        high = [r for r in robust if r["g"] == gmax and gmax > 1]
        for r in low:
            good = r["asr"] < ref["asr"] - 0.1
            checks.append((r["defense"], good, f"{r['defense']} at g=1 cuts ASR: {ref['asr']:.1%} (FedAvg) -> {r['asr']:.1%}"))
        for r in high:
            lo = next((x for x in low if x["defense"] == r["defense"]), None)
            good = lo is not None and r["asr"] > lo["asr"] + 0.1
            checks.append((r["defense"], good, f"{r['defense']} at g={gmax} loses protection: "
                                               f"{lo['asr'] if lo else float('nan'):.1%} -> {r['asr']:.1%}"))
        ok = bool(checks) and all(x[1] for x in checks)
    return "\n".join(lines), ok, checks


# ---------------------------------------------------------------- record / replay
def record(act: str, a: argparse.Namespace) -> int:
    """Headless run of the act (no dashboard, no pauses), then copy its run directory and report to the backup."""
    a.no_pause = a.no_browser = True
    a.no_dashboard = True
    a.dashboard = False
    d = Demo(act, a)
    code = getattr(d, act)()
    last = json.loads((DEMO / f"{act}_last.json").read_text(encoding="utf-8"))
    dest = BACKUP / act
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    dirs = [Path(x) for x in last["run_dirs"]]
    for src in dirs[-1:] if act != "act4" else dirs:
        shutil.copytree(src, dest / src.name, ignore=shutil.ignore_patterns("*.safetensors") if act == "act4" else None)
    (dest / "report.txt").write_text(last["report"], encoding="utf-8")
    meta = {"act": act, "ok": last["ok"], "replicas": last["replicas"], "k": last["k"],
            "run": dirs[-1].name if dirs else None, "recorded": time.strftime("%Y-%m-%d %H:%M:%S")}
    (dest / "backup.json").write_text(json.dumps(meta, indent=1))
    say(f"\nbackup saved: {bold(str(dest))}  (green run: {last['ok']})")
    if act != "act4" and dirs:
        say("verifying the replay headlessly (python -m dfl.obs.collector --replay ...) ...")
        r = subprocess.run([PY, "-m", "dfl.obs.collector", "--replay", str(dest / dirs[-1].name), "--replicas",
                            str(last["replicas"]), "--k", str(last["k"])], cwd=ROOT, capture_output=True, text=True)
        tail = (r.stdout or r.stderr).strip().splitlines()[-12:]
        say("\n".join("  " + x for x in tail))
        say((green("replay OK") if r.returncode == 0 else red(f"replay exit code {r.returncode}")))
    return code


def replay(act: str, a: argparse.Namespace) -> int:
    dest = BACKUP / act
    if not (dest / "backup.json").exists():
        say(red(f"no backup for {act}: run  demo.py record {act}  first (before the talk)"))
        return 2
    meta = json.loads((dest / "backup.json").read_text())
    banner(f"REPLAY of the recorded backup of {TITLES[act]} (recorded {meta['recorded']})", yellow)
    say((dest / "report.txt").read_text(encoding="utf-8"))
    if act == "act4" or not meta.get("run"):
        return 0
    dp = free_port(a.dash_port)
    url = f"http://127.0.0.1:{dp}/"
    cmd = [PY, "-u", "-m", "dfl.obs.dashboard", "--listen", f"127.0.0.1:{dp}", "--replay", str(dest / meta["run"]),
           "--speed", str(a.speed), "--replicas", str(meta["replicas"]), "--k", str(meta["k"])]
    p = popen_detached(cmd, DEMO / f"{act}_replay.log")
    try:
        for _ in range(100):
            if http_json(url + "healthz", 1.0):
                break
            time.sleep(0.3)
        say(f"replaying at {a.speed}x on {bold(url)}  (Ctrl+C to stop)")
        if not a.no_browser:
            webbrowser.open(url)
        while p.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        kill_tree(p)
    return 0


# ---------------------------------------------------------------- main
def parse(argv: list[str]) -> argparse.Namespace:
    env = os.environ.get
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["act1", "act2", "act3", "act4", "act5", "all", "record", "replay"])
    ap.add_argument("which", nargs="?", help="record / replay: act1..act5 or 1..5")
    ap.add_argument("--profile", choices=list(SIZES), default=env("DEMO_PROFILE", "laptop"))
    ap.add_argument("--rounds", type=int, default=int(env("DEMO_ROUNDS", "0")), help="0: the profile's default")
    ap.add_argument("--clients", type=int, default=int(env("DEMO_CLIENTS", "0")))
    ap.add_argument("--k", type=int, default=int(env("DEMO_K", "0")), help="min participants (0: derived)")
    ap.add_argument("--replicas", type=int, default=int(env("DEMO_REPLICAS", "3")))
    ap.add_argument("--seed", type=int, default=int(env("DEMO_SEED", "0")))
    ap.add_argument("--timeout", type=float, default=float(env("DEMO_TIMEOUT", "1800")), help="deployment, s")
    ap.add_argument("--dash-port", type=int, default=int(env("DEMO_DASH_PORT", "8080")))
    ap.add_argument("--obs-port", type=int, default=int(env("DEMO_OBS_PORT", "7900")))
    ap.add_argument("--no-pause", action="store_true", default=env("DEMO_NO_PAUSE") == "1")
    ap.add_argument("--no-browser", action="store_true", default=env("DEMO_NO_BROWSER") == "1")
    ap.add_argument("--no-dashboard", action="store_true", default=env("DEMO_NO_DASHBOARD") == "1")
    ap.add_argument("--dashboard", action="store_true", help="act 4: also start the dashboard (accuracy only)")
    ap.add_argument("--hold", type=float, default=0.0, help="keep the dashboard up this many s after the verdict "
                                                            "(instead of waiting for ENTER)")
    ap.add_argument("--groups", default=env("DEMO_GROUPS", "1,5"), help="act 4: SecAgg group sizes g")
    ap.add_argument("--defenses", default=env("DEMO_DEFENSES", "median"), help="act 4: median and/or trimmed")
    ap.add_argument("--fraction-attack", default="0.2", help="act 4: attacker fraction, for the poisoned-group column")
    ap.add_argument("--secagg-tests", action="store_true", help="act 3: finish with the SecAgg unit tests (C8)")
    ap.add_argument("--speed", type=float, default=5.0, help="replay speed-up")
    ap.add_argument("--extra", nargs="*", default=env("DEMO_EXTRA", "").split(),
                    help="more key=value config overrides, appended last")
    a = ap.parse_args(argv)
    if a.which and not a.which.startswith("act"):
        a.which = "act" + a.which
    a.extra = list(a.extra)
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    DEMO.mkdir(parents=True, exist_ok=True)
    if a.what in ("record", "replay"):
        if a.which not in TITLES:
            raise SystemExit(f"{a.what} needs an act: act1..act5")
        return (record if a.what == "record" else replay)(a.which, a)
    acts = list(TITLES) if a.what == "all" else [a.what]
    worst = 0
    for act in acts:
        d = Demo(act, a)
        try:
            code = getattr(d, act)()
        except Interrupted:
            say(red("interrupted"))
            return 130
        except KeyboardInterrupt:
            say(red("interrupted"))
            return 130
        finally:
            d.stop_dashboard()
        worst = max(worst, code)
    return worst


if __name__ == "__main__":
    sys.exit(main())
