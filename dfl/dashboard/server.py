"""Live dashboard (WS0): FastAPI + WebSocket + one self-contained page (no CDN, works offline).

    python -m dfl.dashboard                 # follow the newest deployed run in runs/ (switches by itself)
    python -m dfl.dashboard --run RUN_DIR   # one run
    then open http://127.0.0.1:8050

Endpoints: /  the page; /ws  snapshots twice a second; /api/state  one snapshot as JSON;
/metrics  Prometheus text format for plotting elsewhere.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, PlainTextResponse

from dfl.dashboard.state import RunState, latest_run
from dfl.runs import RUNS_ROOT

PAGE = Path(__file__).with_name("index.html")


class Watcher:
    def __init__(self, run: Path | None, follow: bool):
        self.follow = follow
        self.state: RunState | None = RunState(run) if run else None

    async def loop(self) -> None:
        tick = 0
        while True:
            if self.follow:
                newest = latest_run(RUNS_ROOT)
                if newest is not None and (self.state is None or newest != self.state.dir):
                    self.state = RunState(newest)
            if self.state is not None:
                await asyncio.to_thread(self.state.refresh)
                if tick % 20 == 0:  # live checkers every ~10 s, off the event loop
                    await asyncio.to_thread(self.state.run_checkers)
            tick += 1
            await asyncio.sleep(0.5)

    def snapshot(self) -> dict:
        return self.state.snapshot() if self.state else {"run": None}


def build_app(watcher: Watcher) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(watcher.loop())
        yield
        task.cancel()

    app = FastAPI(title="DFL dashboard", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def page() -> str:
        return PAGE.read_text(encoding="utf-8")

    @app.get("/api/state")
    async def state() -> dict:
        return watcher.snapshot()

    @app.websocket("/ws")
    async def ws(sock: WebSocket) -> None:
        await sock.accept()
        try:
            while True:
                await sock.send_json(watcher.snapshot())
                await asyncio.sleep(0.5)
        except (WebSocketDisconnect, RuntimeError):
            pass

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics() -> str:
        s = watcher.snapshot()
        if not s.get("run"):
            return ""
        lines = [f'dfl_raft_term{{node="{n}"}} {v["term"]}' for n, v in s["nodes"].items()]
        lines += [f'dfl_raft_leader{{node="{n}"}} {int(v["role"] == "leader")}' for n, v in s["nodes"].items()]
        rows = [r for r in s["rows"] if r.get("committed_round")]
        if rows:
            last = rows[-1]
            lines.append(f"dfl_committed_rounds {last['committed_round']}")
            for k in ("test_acc", "asr", "bytes_up", "bytes_down"):
                if last.get(k) is not None:
                    lines.append(f"dfl_{k} {last[k]}")
        for name, (status, _) in (s.get("checks") or {}).items():
            lines.append(f'dfl_checker_pass{{checker="{name}"}} {int(status == "pass")}')
        return "\n".join(lines) + "\n"

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path)
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    watcher = Watcher(a.run, follow=a.run is None)
    uvicorn.run(build_app(watcher), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
