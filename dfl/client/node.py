"""A federated client process.

    python -m dfl.client.node --config experiments/e1/iid.yaml --index 0 [key=value ...]

Loads only its own shard file, joins the leader, and for every RoundStart that
names it: fetch the model by hash (verified), train, upload the delta to the
blob store, SubmitUpdate with the fence token. Resubmission after a timeout is
safe: the leader answers DUPLICATE.

Device-level faults for local runs without Docker, read from the same `sim`
config block the emulator uses:
  sim.slowdown[index]  slow device: training wall time is stretched by this factor
  sim.crash[index]     the process exits abruptly (no goodbye) when that round starts
  sim.dropout_prob     the client silently skips a round
Network faults (delay, loss, partitions) come from the chaos engine, not from here.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import grpc
import torch

from dfl.blobstore.pool import BlobPool
from dfl.common.seeds import rng, set_global_determinism
from dfl.common.serialize import bytes_to_vector, vector_to_bytes
from dfl.config import config_hash, load_config
from dfl.data.shards import load_shard
from dfl.data.split import client_id
from dfl.interfaces import RoundContext, Shard
from dfl.plugins.trainers.sgd import SGDTrainer
from dfl.proto import fl_pb2 as pb
from dfl.proto import fl_pb2_grpc as rpc

log = logging.getLogger("dfl.client")
RETRYABLE = {grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED}


class ClientNode:
    def __init__(self, cfg: dict, index: int, state_dir: Path):
        self.cfg = cfg
        self.dcfg = cfg["deploy"]
        self.index = index
        self.cid = client_id(index)
        self.cfg_hash = config_hash(cfg)
        self.seed = int(cfg["seed"])
        set_global_determinism(self.seed)
        n = int(cfg["clients"]["n"])
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // (n + 1)))

        d = load_shard(cfg, index)  # this client's data only
        dev = self.dcfg["client_device"]
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = dev
        self.shard = Shard(self.cid, d["x"].to(dev), d["y"].to(dev))
        self.trainer = SGDTrainer(cfg["train"], int(d["x"].shape[1]), int(d["num_classes"]), dev)

        sim = cfg["sim"]
        self.slowdown = float({int(k): v for k, v in (sim.get("slowdown") or {}).items()}.get(index, 1.0))
        self.crash_round = {int(k): int(v) for k, v in (sim.get("crash") or {}).items()}.get(index)
        self.dropout_prob = float(sim.get("dropout_prob", 0.0))

        self.blobs = BlobPool(self.dcfg["blobs"])
        self.state_path = state_dir / f"{self.cid}.json"
        self.events_path = state_dir / f"{self.cid}.jsonl"
        state_dir.mkdir(parents=True, exist_ok=True)
        st = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.highest_term = int(st.get("highest_term", 0))
        self.busy: set[int] = set()
        # One round at a time: the trainer owns a single model object.
        self.round_lock = asyncio.Lock()
        self.newest_round = -1          # highest round id announced by the leader
        # round_id -> submission with no definite answer yet (lost reply, NOT_LEADER, failover)
        self.unacked: dict[int, pb.SubmitUpdateRequest] = {}
        self.abandon_stale = bool(self.dcfg.get("abandon_stale", False))

    # ------------------------------------------------------------------ persistence
    def _see_term(self, term: int) -> bool:
        """Fencing: refuse anything from a lower term than we have seen. Persisted."""
        if term < self.highest_term:
            return False
        if term > self.highest_term:
            self.highest_term = term
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"highest_term": term}))
            os.replace(tmp, self.state_path)
        return True

    def _event(self, **row) -> None:
        row.update(t=time.time(), client_id=self.cid)
        with self.events_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    # ------------------------------------------------------------------ rpc helpers
    async def _call(self, method: str, req, timeout=None):
        """Call `method` on the current leader stub. The stub is looked up on every attempt, so
        a retry after a failover goes to the new leader, not the closed old channel."""
        timeout = timeout or float(self.dcfg["rpc_timeout_s"])
        retries = int(self.dcfg["rpc_retries"])
        for attempt in range(retries + 1):
            try:
                return await getattr(self.stub, method)(req, timeout=timeout)
            except grpc.aio.UsageError as e:  # channel closed under us during reconnection
                if attempt == retries:
                    raise grpc.aio.AioRpcError(grpc.StatusCode.UNAVAILABLE, None, None, str(e)) from e
            except grpc.aio.AioRpcError as e:
                if e.code() not in RETRYABLE or attempt == retries:
                    raise
                await asyncio.sleep(min(2.0, 0.2 * 2**attempt) * (0.5 + random.random()))

    # ------------------------------------------------------------------ main loop
    def _coordinator_addrs(self) -> list[str]:
        replicas = self.dcfg.get("replicas") or []
        return [r["client"] for r in replicas] or [self.dcfg["coordinator"]]

    async def _find_leader(self, deadline: float) -> tuple[grpc.aio.Channel, pb.JoinReply]:
        """Try every coordinator, following NOT_LEADER hints, until one accepts the join."""
        addrs = self._coordinator_addrs()
        i = 0
        hint = ""
        while True:
            addr = hint or addrs[i % len(addrs)]
            hint = ""
            i += 1
            ch = grpc.aio.insecure_channel(addr)
            stub = rpc.CoordinatorStub(ch)
            try:
                reply = await stub.Join(pb.JoinRequest(client_id=self.cid, n_samples=len(self.shard)),
                                        timeout=3)
                self._see_term(reply.term)
                if reply.ack.status == pb.ACCEPTED:
                    return ch, reply
                hint = reply.ack.leader_hint
            except grpc.aio.AioRpcError:
                pass
            await ch.close()
            if time.monotonic() > deadline:
                raise TimeoutError(f"{self.cid}: no coordinator accepted the join")
            await asyncio.sleep(0.2 if hint else 0.5)

    async def run(self) -> None:
        start_deadline = time.monotonic() + float(self.dcfg["start_timeout_s"])
        while True:
            ch, reply = await self._find_leader(max(start_deadline, time.monotonic() + 60))
            if reply.config_hash != self.cfg_hash:
                raise SystemExit(f"{self.cid}: config mismatch with coordinator; refusing to train")
            self.stub = rpc.CoordinatorStub(ch)
            log.info("%s joined (n=%d, term=%d)", self.cid, len(self.shard), reply.term)
            self._event(kind="joined", term=reply.term)
            for req in list(self.unacked.values()):  # submissions whose fate we never learned
                asyncio.create_task(self._submit(req, resubmit=True))
            hb = asyncio.create_task(self._heartbeats())
            finished = False
            try:
                stream = self.stub.Subscribe(pb.SubscribeRequest(client_id=self.cid,
                                                                 highest_term_seen=self.highest_term))
                async for ev in stream:
                    if await self._dispatch(ev):
                        finished = True
                        break
            except grpc.aio.AioRpcError as e:
                log.warning("%s: stream to coordinator lost (%s); finding the leader", self.cid,
                            e.code().name)
            finally:
                hb.cancel()
                await ch.close()
            if finished:
                return
            await asyncio.sleep(0.2)

    async def _heartbeats(self) -> None:
        period = float(self.dcfg["heartbeat_s"])
        while True:
            try:
                await self.stub.Heartbeat(pb.HeartbeatRequest(client_id=self.cid,
                                                              highest_term_seen=self.highest_term),
                                          timeout=period)
            except grpc.aio.AioRpcError:
                pass
            await asyncio.sleep(period)

    async def _dispatch(self, ev: pb.CoordinatorEvent) -> bool:
        kind = ev.WhichOneof("event")
        msg = getattr(ev, kind)
        if not self._see_term(msg.fence.term):
            self._event(kind=kind, round_id=msg.fence.round_id, status="ignored_stale_term")
            return False
        if kind == "round_start":
            self.newest_round = max(self.newest_round, msg.fence.round_id)
            r = msg.fence.round_id
            if self.cid in msg.cohort and r not in self.busy:
                self.busy.add(r)
                asyncio.create_task(self._do_round(msg))
            elif r in self.unacked:
                # A new leader re-announced a round we already trained for: resubmit the same
                # update under the new fence. The leader answers ACCEPTED or DUPLICATE, never
                # counts it twice.
                old = self.unacked[r]
                req = pb.SubmitUpdateRequest()
                req.CopyFrom(old)
                req.fence.CopyFrom(msg.fence)
                asyncio.create_task(self._submit(req, resubmit=True))
        elif kind == "finished":
            log.info("%s: training finished after %d rounds", self.cid, msg.committed_rounds)
            return True
        return False

    async def _do_round(self, rs: pb.RoundStart) -> None:
        r = rs.fence.round_id
        if self.crash_round is not None and r >= self.crash_round:
            log.warning("%s: crashing at round %d", self.cid, r)
            self._event(kind="crash", round_id=r)
            os._exit(137)  # abrupt, like SIGKILL: no cleanup, no goodbye
        if rng(self.seed, "dropout", r, self.cid).random() < self.dropout_prob:
            self._event(kind="round", round_id=r, status="dropped_out")
            return
        async with self.round_lock:
            if r < self.newest_round:
                # A newer round was announced while this one waited behind a slow one: it is
                # certainly late, so do not even start. (The round in flight still finishes and
                # submits, and the leader rejects it as late; that is the behaviour E4 measures.)
                self._event(kind="round", round_id=r, status="skipped_superseded")
                return
            await self._train_and_submit(rs)

    async def _train_and_submit(self, rs: pb.RoundStart) -> None:
        r = rs.fence.round_id
        t0 = time.monotonic()
        model_bytes = await asyncio.to_thread(self.blobs.get, rs.model_hash)  # verified by hash
        model = bytes_to_vector(model_bytes, self.device)
        ctx = RoundContext(r, self.seed, model, self.cfg, client_id=self.cid, n_samples=len(self.shard),
                           min_participants=int(self.cfg["round"]["min_participants"]))
        if self.abandon_stale:
            ctx.extra["should_stop"] = lambda: self.newest_round > r
        t_train = time.monotonic()
        delta, n_k, loss = await asyncio.to_thread(self.trainer.train, model, self.shard, ctx)
        train_s = time.monotonic() - t_train
        if self.slowdown > 1.0:  # a slower device takes proportionally longer
            await asyncio.sleep((self.slowdown - 1.0) * train_s)
        if self.abandon_stale and self.newest_round > r:
            self._event(kind="round", round_id=r, status="abandoned_stale", train_s=train_s)
            return

        weight = float(n_k) if self.cfg["aggregation"]["weighting"] == "samples" else 1.0
        data = vector_to_bytes(delta.cpu())
        update_hash, replicas = await asyncio.to_thread(self.blobs.put, data, "update")
        req = pb.SubmitUpdateRequest(fence=rs.fence, client_id=self.cid, update_hash=update_hash,
                                     n_samples=n_k, weight=weight, bytes_down=len(model_bytes),
                                     bytes_up=len(data))
        status = await self._submit(req)
        self._event(kind="round", round_id=r, status=status, update_hash=update_hash, n=n_k,
                    loss=loss, train_s=train_s, total_s=time.monotonic() - t0, replicas=replicas,
                    bytes_down=len(model_bytes), bytes_up=len(data))
        log.info("%s round %d: %s (train %.1fs, loss %.4f)", self.cid, r, status, train_s, loss)

    DEFINITE = {"ACCEPTED", "DUPLICATE", "REJECTED_LATE", "REJECTED_CONFLICT", "REJECTED_NOT_IN_COHORT",
                "REJECTED_BAD_HASH"}

    async def _submit(self, req: pb.SubmitUpdateRequest, resubmit: bool = False) -> str:
        """Submit, remembering the request until some leader gives a definite answer.
        NOT_LEADER, a stale-term rejection or a lost call keep it for resubmission once the
        client has found the new leader."""
        r = req.fence.round_id
        self.unacked[r] = req
        try:
            ack = await self._call("SubmitUpdate", req)
            status = pb.Status.Name(ack.ack.status)
            if ack.fence.term:
                self._see_term(ack.fence.term)
        except grpc.aio.AioRpcError as e:
            status = f"rpc_error:{e.code().name}"
        if status in self.DEFINITE:
            self.unacked.pop(r, None)
        if resubmit:
            self._event(kind="resubmit", round_id=r, status=status, term=req.fence.term)
            log.info("%s resubmitted round %d: %s", self.cid, r, status)
        return status


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = load_config(a.config, a.overrides)
    state_dir = Path(a.state_dir or cfg["deploy"]["state_dir"]) / "clients"
    asyncio.run(ClientNode(cfg, a.index, state_dir).run())


if __name__ == "__main__":
    main(sys.argv[1:])
