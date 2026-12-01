"""Per-node supervisor: runs one node's share of a plan.json.

    python -m dfl.deploy.agent --plan PLAN.json --host auto|<host> [--parent-pid PID]

On start it writes the node's routes file (<node dir>/routes/<host>.json, exported to every
child as DFL_ROUTES), starts one chaos proxy per link of the node (dfl.chaos.proxy), opens its
control port and spawns the node's processes with DFL_OBS_NODE=<proc name> and DFL_OBS_ADDR
(when the plan has a collector). Exited processes are restarted per their policy
(always | on_crash | never, after delay_s). Every start, exit, kill, pause and resume is
emitted as a `proc` event {host, proc, name, role, event, pid, rc, starts} with event one of
start | exit | killed | paused | resumed | restarted | stopped | spawn_failed (dfl.obs.emit; also
written to <node dir>/obs/). Every 5 s and at shutdown the agent emits `obs` with emit.stats().

Node dir: <local_root>/ (per run); process stdout/stderr go to <node dir>/logs/<name>.log.

Control API: JSON over TCP, one request object per line, one reply object per line.
  {"op": "ping"}                                       -> {"ok": true, "host": ...}
  {"op": "status"}                                     -> procs and links with rules and stats
  {"op": "set_rule", "key": K, "rule": {...}, "dst_names": [..] | null, "ports": [..] | null}
  {"op": "clear_rule", "key": K | null, "dst_names": .., "ports": ..}   (null key: all but baseline)
  {"op": "kill", "name": P, "restart_after": s | null}  null: per policy; < 0: stay down
  {"op": "pause" | "resume" | "restart" | "start", "name": P}
  {"op": "events", "pos": {dir: B} | null, "kinds": [..] | null}   coordinator events of this node's coord
      procs (<run dir>/coordinator_events.jsonl) after byte B of each -> {"ok", "pos": {dir: B'}, "events": [..]}
      (complete lines only; the chaos engine's at_phase source)
  {"op": "shutdown"}                                   stop every process, then exit
Kill is SIGKILL (TerminateProcess on Windows); pause/resume are SIGSTOP/SIGCONT on POSIX and
NtSuspendProcess/NtResumeProcess on Windows.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from dfl.chaos.proxy import LinkProxy
from dfl.chaos.rules import Rule
from dfl.deploy import plan_schema
from dfl.obs import emit

log = logging.getLogger("dfl.agent")
WIN = sys.platform == "win32"
POLL_S = 0.1
OBS_EVERY_S = 5.0
STOP_GRACE_S = 10.0


def node_dir(plan: dict) -> Path:
    """local_root is the per-run node directory (dfl.deploy.plan); the same path on every node."""
    return Path(plan["local_root"])


def safe(name: str) -> str:
    return name.replace(":", "_").replace("/", "_").replace("\\", "_")


def find_host(plan: dict, host: str = "auto") -> str:
    """The plan host this machine is: SLURMD_NODENAME or the hostname (short or full)."""
    hosts = [n["host"] for n in plan["nodes"]]
    if host != "auto":
        if host not in hosts:
            raise SystemExit(f"host {host!r} is not in the plan ({hosts})")
        return host
    if len(hosts) == 1:
        return hosts[0]
    names = [os.environ.get("SLURMD_NODENAME", ""), socket.gethostname(), socket.getfqdn()]
    for n in [x for x in names if x]:
        for h in hosts:
            if n == h or n.split(".")[0] == h.split(".")[0]:
                return h
    raise SystemExit(f"cannot tell which plan host this is ({names}); pass --host")


def coord_run_dirs(plan: dict, host: str) -> list[Path]:
    """--run-dir of every coordinator proc of `host` (deduplicated, in plan order)."""
    out: list[Path] = []
    for n in plan["nodes"]:
        if n["host"] != host:
            continue
        for p in n["procs"]:
            argv = p["argv"]
            if p["role"] == "coord" and "--run-dir" in argv[:-1]:
                d = Path(argv[argv.index("--run-dir") + 1])
                if d not in out:
                    out.append(d)
    return out


def read_events(path: Path, pos: int, kinds: list[str] | None = None, limit: int = 1 << 20) -> tuple[int, list]:
    """JSON lines of `path` from byte `pos` (complete lines only, at most ~`limit` bytes): (next pos, records
    whose `event` is in `kinds`, or all of them). Binary offsets, so line endings never shift them."""
    if not path.exists():
        return pos, []
    out, start = [], pos
    with path.open("rb") as f:
        f.seek(pos)
        for raw in f:
            if not raw.endswith(b"\n"):
                break  # a line still being written
            pos += len(raw)
            if raw.strip():
                with contextlib.suppress(ValueError):
                    rec = json.loads(raw)
                    if kinds is None or rec.get("event") in kinds:
                        out.append(rec)
            if pos - start >= limit:
                break
    return pos, out


# ------------------------------------------------------------------ process control (portable)
# Windows notes. (1) A venv's python.exe is a redirector that runs the real interpreter as its
# child, so Popen.pid is not the process doing the work: pause/resume/kill act on the whole tree.
# (2) There is no process-group death on Windows: every child is created suspended, put in a
# Job Object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE and resumed, so when the owner of the job
# (this agent, or dfl.deploy.local for its agents) dies in any way, the OS kills the whole tree.
_k32 = None


def _kernel32():
    global _k32
    if _k32 is None:
        import ctypes
        from ctypes import wintypes as w

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.restype = w.HANDLE
        k.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        k.CloseHandle.argtypes = [w.HANDLE]
        k.GetExitCodeProcess.argtypes = [w.HANDLE, ctypes.POINTER(w.DWORD)]
        k.TerminateProcess.argtypes = [w.HANDLE, ctypes.c_uint]
        k.CreateJobObjectW.restype = w.HANDLE
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        k.CreateToolhelp32Snapshot.restype = w.HANDLE
        k.CreateToolhelp32Snapshot.argtypes = [w.DWORD, w.DWORD]
        k.Process32FirstW.argtypes = [w.HANDLE, ctypes.c_void_p]
        k.Process32NextW.argtypes = [w.HANDLE, ctypes.c_void_p]
        _k32 = k
    return _k32


def _nt_call(pid: int, fn: str) -> None:
    import ctypes

    k32 = _kernel32()
    nt = ctypes.WinDLL("ntdll")
    getattr(nt, fn).argtypes = [ctypes.c_void_p]
    h = k32.OpenProcess(0x0800, False, pid)  # PROCESS_SUSPEND_RESUME
    if not h:
        raise OSError(f"OpenProcess({pid}) failed")
    try:
        status = getattr(nt, fn)(h)
        if status != 0:
            raise OSError(f"{fn}({pid}) returned NTSTATUS {status & 0xFFFFFFFF:#x}")
    finally:
        k32.CloseHandle(h)


def win_descendants(pid: int) -> list[int]:
    """Pids of every live descendant of `pid` (Toolhelp snapshot), parents before children."""
    import ctypes
    from ctypes import wintypes as w

    class Entry(ctypes.Structure):
        _fields_ = [("dwSize", w.DWORD), ("cntUsage", w.DWORD), ("th32ProcessID", w.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", w.DWORD), ("cntThreads", w.DWORD),
                    ("th32ParentProcessID", w.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", w.DWORD),
                    ("szExeFile", ctypes.c_wchar * 260)]

    k32 = _kernel32()
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if not snap or snap == w.HANDLE(-1).value:
        return []
    children: dict[int, list[int]] = {}
    try:
        e = Entry()
        e.dwSize = ctypes.sizeof(Entry)
        ok = k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            children.setdefault(e.th32ParentProcessID, []).append(e.th32ProcessID)
            ok = k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        k32.CloseHandle(snap)
    out, todo = [], [pid]
    while todo:
        for c in children.get(todo.pop(0), []):
            if c not in out and c != pid:
                out.append(c)
                todo.append(c)
    return out


def _win_terminate(pid: int) -> None:
    k32 = _kernel32()
    h = k32.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
    if h:
        k32.TerminateProcess(h, 137)
        k32.CloseHandle(h)


class KillJob:
    """A Windows Job Object whose processes all die when its last handle closes (owner death)."""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes as w

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]

        class Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = _kernel32()
        self.handle = k32.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(f"CreateJobObject failed ({ctypes.get_last_error()})")
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError(f"SetInformationJobObject failed ({ctypes.get_last_error()})")

    def assign(self, p: subprocess.Popen) -> bool:
        return bool(_kernel32().AssignProcessToJobObject(self.handle, int(p._handle)))


_job: KillJob | None = None


def spawn(argv: list[str], **kw) -> subprocess.Popen:
    """Popen that, on Windows, ties the child's whole tree to this process's kill-on-close job.
    The child starts suspended, so it cannot spawn anything outside the job before it is in it."""
    global _job
    if not WIN:
        return subprocess.Popen(argv, start_new_session=True, **kw)
    # Plans are portable (repo-relative POSIX paths, e.g. --python .venv/Scripts/python.exe), but Windows
    # cannot start a relative executable written with forward slashes: normalize it to backslashes.
    if argv and "/" in argv[0]:
        argv = [os.path.normpath(argv[0]), *argv[1:]]
    if _job is None:
        try:
            _job = KillJob()
        except OSError as e:
            log.warning("no kill-on-close job object (%s): children may outlive this process", e)
            return subprocess.Popen(argv, **kw)
    p = subprocess.Popen(argv, creationflags=0x4, **kw)  # CREATE_SUSPENDED
    if not _job.assign(p):
        log.warning("AssignProcessToJobObject failed for pid %d", p.pid)
    _nt_call(p.pid, "NtResumeProcess")
    return p


def suspend(p: subprocess.Popen) -> None:
    if WIN:
        for pid in [p.pid, *win_descendants(p.pid)]:
            _nt_call(pid, "NtSuspendProcess")
    else:
        os.kill(p.pid, signal.SIGSTOP)


def resume(p: subprocess.Popen) -> None:
    if WIN:
        for pid in [*win_descendants(p.pid), p.pid]:
            with contextlib.suppress(OSError):
                _nt_call(pid, "NtResumeProcess")
    else:
        os.kill(p.pid, signal.SIGCONT)


def hard_kill(p: subprocess.Popen) -> None:
    with contextlib.suppress(OSError):
        if WIN:
            for pid in reversed(win_descendants(p.pid)):  # the real interpreter under a venv redirector
                _win_terminate(pid)
            p.kill()  # TerminateProcess
        else:
            os.kill(p.pid, signal.SIGKILL)


def pid_alive(pid: int) -> bool:
    if WIN:
        import ctypes
        from ctypes import wintypes as w

        k32 = _kernel32()
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = w.DWORD()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ------------------------------------------------------------------ supervised process
@dataclass
class Proc:
    spec: dict
    popen: subprocess.Popen | None = None
    state: str = "new"  # running | paused | killing | restarting | exited | down (held by chaos)
    rc: int | None = None
    starts: int = 0
    started_at: float = 0.0
    restart_due: float | None = None
    override: float | None = None  # restart delay for the next exit (set by kill)
    hold: bool = False
    history: list[dict] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.spec["name"]

    def view(self) -> dict:
        return {"name": self.name, "role": self.spec["role"], "state": self.state, "rc": self.rc,
                "pid": self.popen.pid if self.popen else None, "starts": self.starts,
                "started_at": self.started_at, "restart_due": self.restart_due}


class Agent:
    def __init__(self, plan: dict, host: str, parent_pid: int | None = None, bind: str = "0.0.0.0"):
        self.plan = plan_schema.validate(plan)
        self.host = host
        self.node = next(n for n in plan["nodes"] if n["host"] == host)
        self.dir = node_dir(plan)
        self.logs = self.dir / "logs"
        self.routes_path = self.dir / "routes" / f"{safe(host)}.json"
        self.parent_pid = parent_pid
        self.bind = bind
        self.procs = {p["name"]: Proc(p) for p in self.node["procs"]}
        self.links: list[LinkProxy] = []
        self.stopping = False
        self.stopped = asyncio.Event()
        self._server: asyncio.base_events.Server | None = None
        self._obs_at = 0.0

    # -------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        self.logs.mkdir(parents=True, exist_ok=True)
        self.routes_path.parent.mkdir(parents=True, exist_ok=True)
        self.routes_path.write_text(json.dumps(self.plan["routes"].get(self.host, {}), indent=1,
                                               sort_keys=True), encoding="utf-8")
        emit.configure(self.dir / "obs", node=f"agent@{self.host}", push=self.plan.get("obs_addr"))
        for i, ln in enumerate(self.node["links"]):
            seed = zlib.crc32(f"{self.plan['run_id']}|{self.host}|{i}".encode())
            lp = LinkProxy(ln["listen_port"], ln["upstream"], name=ln["dst_name"], seed=seed)
            await lp.start()
            self.links.append(lp)
        self._server = await asyncio.start_server(self._client, self.bind, self.node["agent_port"])
        log.info("agent %s: %d links, control on :%d", self.host, len(self.links), self.node["agent_port"])
        for p in self.procs.values():
            self._spawn(p, "start")
        asyncio.ensure_future(self._monitor())

    def _env(self, p: Proc) -> dict[str, str]:
        env = dict(os.environ)
        env.update({"DFL_ROUTES": str(self.routes_path), "DFL_OBS_NODE": p.name, "PYTHONUNBUFFERED": "1"})
        if self.plan.get("obs_addr"):
            env["DFL_OBS_ADDR"] = self.plan["obs_addr"]
        env.update(p.spec.get("env") or {})
        return env

    def _spawn(self, p: Proc, why: str) -> None:
        out = (self.logs / f"{safe(p.name)}.log").open("ab")
        out.write(f"\n==== {time.strftime('%H:%M:%S')} {why} (start {p.starts + 1})\n".encode())
        out.flush()
        try:
            p.popen = spawn(p.spec["argv"], stdout=out, stderr=subprocess.STDOUT, env=self._env(p), cwd=os.getcwd())
        except OSError as e:
            out.close()
            p.state, p.rc, p.popen = "exited", -1, None
            self._proc_event(p, "spawn_failed", error=str(e))
            return
        out.close()  # the child holds its own handle
        p.state, p.rc, p.starts, p.started_at = "running", None, p.starts + 1, time.time()
        p.restart_due, p.override, p.hold = None, None, False
        self._proc_event(p, why)

    def _proc_event(self, p: Proc, event: str, **kw) -> None:
        rec = {"host": self.host, "proc": p.name, "name": p.name, "role": p.spec["role"], "event": event,
               "pid": p.popen.pid if p.popen else None, "rc": p.rc, "starts": p.starts, **kw}
        p.history.append({"t": time.time(), **rec})
        emit.emit("proc", **rec)
        log.info("proc %s %s %s", p.name, event, {k: v for k, v in kw.items()} or "")

    async def _monitor(self) -> None:
        while not self.stopping:
            now = time.monotonic()
            for p in self.procs.values():
                if p.popen is not None and p.state in ("running", "paused"):
                    rc = p.popen.poll()
                    if rc is not None:
                        self._exited(p, rc)
                if p.state == "restarting" and p.restart_due is not None and now >= p.restart_due:
                    self._spawn(p, "restarted")
            if now - self._obs_at >= OBS_EVERY_S:
                self._obs_at = now
                emit.emit("obs", **emit.stats())
            if self.parent_pid and not pid_alive(self.parent_pid):
                log.warning("parent %d is gone: shutting down", self.parent_pid)
                await self.shutdown()
                return
            await asyncio.sleep(POLL_S)

    def _exited(self, p: Proc, rc: int) -> None:
        p.rc = rc
        self._proc_event(p, "exit")
        policy = p.spec["restart"]["policy"]
        delay = float(p.spec["restart"]["delay_s"])
        if p.override is not None:
            delay, restart = p.override, p.override >= 0
        else:
            restart = policy == "always" or (policy == "on_crash" and rc != 0)
        if p.hold or not restart or self.stopping:
            p.state = "down" if (p.hold or p.override is not None) else "exited"
            p.restart_due = None
        else:
            p.state, p.restart_due = "restarting", time.monotonic() + delay
        p.override = None

    async def shutdown(self) -> None:
        if self.stopping:
            return
        self.stopping = True
        live = [p for p in self.procs.values() if p.popen is not None and p.popen.poll() is None]
        for p in live:
            if p.state == "paused":
                with contextlib.suppress(OSError):
                    resume(p.popen)
            if WIN:
                hard_kill(p.popen)  # TerminateProcess of the redirector alone would leave its child
            else:
                with contextlib.suppress(OSError):
                    p.popen.terminate()
        end = time.monotonic() + STOP_GRACE_S
        while time.monotonic() < end and any(p.popen.poll() is None for p in live):
            await asyncio.sleep(0.1)
        for p in live:
            if p.popen.poll() is None:
                hard_kill(p.popen)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.popen.wait(timeout=5)
            p.rc = p.popen.returncode
            p.state = "exited"
            self._proc_event(p, "stopped")
        for lp in self.links:
            await lp.stop()
        if self._server is not None:
            self._server.close()
        emit.emit("obs", **emit.stats())
        emit.flush(1.0)
        self.stopped.set()

    # -------------------------------------------------------------- control API
    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while line := await reader.readline():
                try:
                    reply = await self.handle(json.loads(line))
                except Exception as e:  # a bad request gets an error reply, never kills the agent
                    reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                writer.write((json.dumps(reply) + "\n").encode())
                await writer.drain()
                if reply.get("bye"):
                    break
        except (ConnectionError, OSError):
            pass
        finally:
            with contextlib.suppress(Exception):
                writer.close()

    def _links(self, req: dict) -> list[LinkProxy]:
        names, ports = req.get("dst_names"), req.get("ports")
        return [lp for lp in self.links
                if (names is None or lp.name in names) and (ports is None or lp.listen_port in ports)]

    def _proc(self, req: dict) -> Proc:
        p = self.procs.get(req.get("name", ""))
        if p is None:
            raise KeyError(f"no proc {req.get('name')!r} on {self.host}")
        return p

    async def handle(self, req: dict) -> dict:
        op = req.get("op")
        ok = {"ok": True, "host": self.host}
        if op == "ping":
            return ok
        if op == "status":
            return {**ok, "procs": [p.view() for p in self.procs.values()],
                    "links": [lp.status() for lp in self.links], "stopping": self.stopping}
        if op == "set_rule":
            rule = Rule.from_dict(req.get("rule"))
            hit = self._links(req)
            for lp in hit:
                lp.set_rule(str(req["key"]), rule)
            return {**ok, "ports": [lp.listen_port for lp in hit]}
        if op == "clear_rule":
            hit = self._links(req)
            for lp in hit:
                lp.clear_rule(req.get("key"))
            return {**ok, "ports": [lp.listen_port for lp in hit]}
        if op == "events":
            dirs = coord_run_dirs(self.plan, self.host)
            pos = dict(req.get("pos") or {}) if isinstance(req.get("pos"), dict) else {}
            evs: list = []
            for d in dirs:
                key = d.as_posix()
                pos[key], got = read_events(d / "coordinator_events.jsonl", int(pos.get(key, 0)), req.get("kinds"))
                evs += got
            return {**ok, "pos": pos, "events": evs}
        if op == "shutdown":
            await self.shutdown()
            return {**ok, "bye": True}
        if self.stopping:
            return {"ok": False, "error": "agent is shutting down"}
        p = self._proc(req)
        alive = p.popen is not None and p.popen.poll() is None
        if op == "kill":
            if not alive:
                return {**ok, "noop": f"{p.name} not running ({p.state})"}
            ra = req.get("restart_after")
            p.override = None if ra is None else float(ra)
            p.hold = ra is not None and float(ra) < 0
            p.state = "killing"  # the monitor leaves it alone until we have reaped it
            hard_kill(p.popen)  # works on a paused process too
            self._proc_event(p, "killed", restart_after=ra)
            await asyncio.to_thread(p.popen.wait, 10)
            self._exited(p, p.popen.returncode)
            return {**ok, "state": p.state, "pid": p.popen.pid}
        if op in ("pause", "resume"):
            if not alive:
                return {**ok, "noop": f"{p.name} not running ({p.state})"}
            if (op == "pause") == (p.state == "paused"):
                return {**ok, "noop": f"{p.name} already {p.state}"}
            try:
                (suspend if op == "pause" else resume)(p.popen)
            except (OSError, AttributeError) as e:
                return {"ok": False, "error": f"{op} unsupported here: {e}"}
            p.state = "paused" if op == "pause" else "running"
            self._proc_event(p, "paused" if op == "pause" else "resumed")
            return {**ok, "state": p.state}
        if op in ("restart", "start"):
            if alive and op == "start":
                return {**ok, "noop": f"{p.name} already running"}
            if alive:
                p.override, p.hold, p.state = -1.0, True, "killing"
                hard_kill(p.popen)
                self._proc_event(p, "killed", reason="restart")
                await asyncio.to_thread(p.popen.wait, 10)
                self._exited(p, p.popen.returncode)
            self._spawn(p, "restarted" if op == "restart" else "start")
            return {**ok, "state": p.state, "pid": p.popen.pid if p.popen else None}
        return {"ok": False, "error": f"unknown op {op!r}"}


async def run_agent(plan: dict, host: str, parent_pid: int | None = None) -> None:
    agent = Agent(plan, host, parent_pid)
    await agent.start()
    if not WIN:  # SIGTERM (srun cancel, a parent's terminate) shuts down cleanly instead of orphaning
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGHUP):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.add_signal_handler(sig, lambda: asyncio.ensure_future(agent.shutdown()))
    try:
        await agent.stopped.wait()
        await asyncio.sleep(0.3)  # let the reply to a shutdown request go out
    finally:
        await agent.shutdown()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--host", default="auto")
    ap.add_argument("--parent-pid", type=int, default=None, help="shut down when this process exits")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    plan = plan_schema.load(a.plan)
    host = find_host(plan, a.host)
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run_agent(plan, host, a.parent_pid))


if __name__ == "__main__":
    main(sys.argv[1:])
