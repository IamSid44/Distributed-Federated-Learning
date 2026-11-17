"""Live dashboard server: a FastAPI app over a dfl.obs.collector.Collector, one page, one WebSocket.

    python -m dfl.obs.dashboard --listen 0.0.0.0:8080 [--ingest 0.0.0.0:7900] [--plan plan.json]
                                [--config CFG] [--replay runs/<id> --speed 5] [--status r0=host:port]
                                [--k K] [--replicas N] [--limit leaderless_s=15] [--duration S]

  --ingest   TCP port that dfl.obs.emit pushes to (DFL_OBS_ADDR=host:port); defaults to the plan's obs_addr.
  --replay   feed an existing run directory first (--speed N: N-times real time; omitted: as fast as possible).
             Replay alone uses the event clock (the page stops ticking when the run does).
  --plan     plan.json: coordinator addresses to poll with GetStatus (2 Hz) and the run id (and the run's
             config + overrides when --config is not given).
  --config / --override   the run config (live checkers: K, SecAgg, replicas; the attacker overlay: attack.*),
             with the run's key=value overrides. The page marks the malicious clients and plots the
             backdoor success rate (ASR) the coordinator logs in each metrics row.

Routes: `/` the page, `/ws` snapshot then diffs (coalesced to <= 4 Hz), `/api/snapshot`, `/metrics`
(Prometheus text), `/healthz`.

Reaching it from a laptop when it runs on a cluster node (compute nodes are not routable):

    ssh -L 8080:<node>:8080 user@login        # then open http://localhost:8080

WebSocket messages carry two extra keys added here: `clock` ("wall" | "event") and `server_ts`. A coalesced
diff has the collector's diff shape, except that `event` is replaced by `events` (a list, oldest first).
"""

import argparse
import asyncio
import contextlib
import json
import logging
import sys
import time
from argparse import Namespace
from pathlib import Path

from dfl.obs.collector import (
    Collector,
    LiveState,
    _checks_from_args,
    _parse_hostport,
    run_config,
    status_addrs_from_plan,
)

log = logging.getLogger("dfl.obs.dashboard")
STATIC = Path(__file__).parent / "static"
PUSH_HZ = 4.0
MAX_EVENTS = 200


def merge_diffs(acc: dict | None, d: dict) -> dict:
    """Fold diff `d` into the pending coalesced diff `acc` (None: start one)."""
    ev = d.get("event")
    if acc is None:
        acc = {"type": "diff", "seq": d["seq"], "ts": d["ts"], "events": [], "set": {}, "append": {}}
    acc["seq"], acc["ts"] = d["seq"], d["ts"]
    if ev is not None:
        acc["events"].append(ev)
        del acc["events"][:-MAX_EVENTS]
    for sec, val in d.get("set", {}).items():
        if sec == "cluster":
            acc["set"]["cluster"] = val
        else:
            acc["set"].setdefault(sec, {}).update(val)
    for sec, vals in d.get("append", {}).items():
        acc["append"].setdefault(sec, []).extend(vals)
    return acc


async def _until_disconnect(sock) -> None:
    from fastapi import WebSocketDisconnect

    try:
        while True:
            await sock.receive_text()
    except WebSocketDisconnect:
        return


def create_app(collector: Collector, interval: float = 1.0 / PUSH_HZ):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse, Response

    app = FastAPI(title="dfl dashboard", docs_url=None, redoc_url=None, openapi_url=None)
    state = collector.state
    if collector.metrics is None:
        from dfl.obs.metrics import Metrics

        collector.metrics = Metrics()
    collector.metrics.update(state)  # counters catch up with anything already ingested

    def stamp(msg: dict) -> dict:
        return {**msg, "clock": state.clock, "server_ts": time.time()}

    @app.get("/", include_in_schema=False)
    async def index() -> Response:
        return FileResponse(STATIC / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True, "seq": state.seq, "run_id": state.run_id, "subscribers": len(collector._subs),
                "events": sum(state.stream_counts.values())}

    @app.get("/api/snapshot")
    async def snapshot() -> JSONResponse:
        return JSONResponse(stamp(state.snapshot()))

    @app.get("/metrics")
    async def metrics() -> Response:
        m = collector.metrics
        m.update(state)  # time-driven gauges (leaderless seconds, active faults) move without events
        return Response(m.render() if m.available else b"# prometheus_client not installed\n",
                        media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.websocket("/ws")
    async def ws(sock: WebSocket) -> None:
        await sock.accept()
        loop = asyncio.get_running_loop()
        it = collector.subscribe().__aiter__()
        nxt = asyncio.ensure_future(it.__anext__())
        gone = asyncio.ensure_future(_until_disconnect(sock))
        pending: dict | None = None
        last, snap_seq = -1e9, -1
        try:
            while True:
                wait = None if pending is None else max(0.0, last + interval - loop.time())
                done, _ = await asyncio.wait({nxt, gone}, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
                if gone in done:
                    break
                if nxt in done:
                    try:
                        msg = nxt.result()
                    except StopAsyncIteration:  # the collector closed
                        break
                    nxt = asyncio.ensure_future(it.__anext__())
                    if msg.get("type") == "snapshot":  # a snapshot supersedes whatever was pending
                        pending, snap_seq = None, msg["seq"]
                        await sock.send_text(json.dumps(stamp(msg), default=str))
                        last = loop.time()
                    elif msg["seq"] > snap_seq:
                        pending = merge_diffs(pending, msg)
                if pending is not None and loop.time() - last >= interval:
                    await sock.send_text(json.dumps(stamp(pending), default=str))
                    pending, last = None, loop.time()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            for t in (nxt, gone):
                t.cancel()
            for t in (nxt, gone):
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
            with contextlib.suppress(Exception):
                await it.aclose()

    return app


# ---------------------------------------------------------------- CLI
async def _amain(a: Namespace) -> None:
    import uvicorn

    plan = json.loads(Path(a.plan).read_text()) if a.plan else None
    cfg = run_config(a, plan)
    ingest = a.ingest or (f"0.0.0.0:{plan['obs_addr'].rpartition(':')[2]}" if plan and plan.get("obs_addr") else None)
    live = bool(ingest or a.status or (plan and not a.replay))
    state = LiveState(_checks_from_args(a, cfg), clock="wall" if live or not a.replay else "event", cfg=cfg)
    if plan:
        state.run_id = plan.get("run_id")
    col = Collector(state)
    app = create_app(col)
    host, port = _parse_hostport(a.listen)
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning", ws_max_size=2**20))
    serving = asyncio.ensure_future(server.serve())
    try:
        if ingest:
            ih, ip = _parse_hostport(ingest)
            print(f"ingesting emit() records on {ih}:{await col.serve(ih, ip)}", flush=True)
        addrs = status_addrs_from_plan(plan) if plan else {}
        for s in a.status:
            name, _, addr = s.rpartition("=")
            addrs[name or addr] = addr
        if addrs:
            col.poll_status(addrs, a.poll_hz)
        print(f"dashboard on http://{host}:{port}/", flush=True)
        if a.replay:
            n = await col.replay(a.replay, a.state_dir, a.speed)
            print(f"replayed {n} events from {a.replay}", flush=True)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(serving), a.duration)
    finally:
        server.should_exit = True
        await col.close()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await asyncio.wait_for(serving, 5.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dfl.obs.dashboard", description="live dashboard for a DFL run")
    ap.add_argument("--listen", default="0.0.0.0:8080", help="host:port for the web page (default 0.0.0.0:8080)")
    ap.add_argument("--ingest", help="host:port for emit() pushes (default: the plan's obs_addr port)")
    ap.add_argument("--plan", help="plan.json: coordinator status addresses, obs_addr, run_id")
    ap.add_argument("--status", action="append", default=[], help="[id=]host:port of a coordinator to poll")
    ap.add_argument("--poll-hz", type=float, default=2.0)
    ap.add_argument("--replay", help="run directory to replay into the dashboard")
    ap.add_argument("--state-dir", help="replay: the run's state dir (default: <run>/state or config's)")
    ap.add_argument("--speed", type=float, default=None, help="replay speed-up (default: as fast as possible)")
    ap.add_argument("--config", help="run config (K, SecAgg, replicas, attack) for the live checkers")
    ap.add_argument("--override", action="append", default=[],
                    help="key=value applied to --config, as the run applies it (repeatable)")
    ap.add_argument("--k", type=int, default=None, help="override K (round.min_participants)")
    ap.add_argument("--replicas", type=int, default=None)
    ap.add_argument("--skew-ms", type=float, default=1.0)
    ap.add_argument("--limit", action="append", default=[], help="liveness limit, e.g. leaderless_s=15")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_amain(a))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
