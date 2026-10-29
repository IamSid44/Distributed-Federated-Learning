"""The coordinator: drives rounds and serves clients over gRPC.

    python -m dfl.coordinator.server --config experiments/e1/iid.yaml [key=value ...]

Every round transition is proposed to the replicated log and acted on only
after it commits (section 6). Clients only ever talk to the leader; tensors
move through the blob store, the coordinator sees hashes.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import grpc

from dfl.blobstore.pool import BlobPool
from dfl.common.hashing import tensor_hash
from dfl.common.seeds import rng, set_global_determinism
from dfl.common.serialize import bytes_to_vector, vector_to_bytes
from dfl.config import config_hash, load_config
from dfl.coordinator.log import LocalLog, NotLeader, ReplicatedLog
from dfl.coordinator.state import Phase
from dfl.core.round_policy import DeadlinePolicy, cohort_size
from dfl.data.datasets import load_dataset
from dfl.data.split import split_for_run
from dfl.interfaces import ClientInfo, RoundContext, WeightedInput
from dfl.plugins.aggregators import build_aggregator
from dfl.plugins.selectors import SELECTORS
from dfl.plugins.trainers.sgd import SGDTrainer
from dfl.proto import fl_pb2 as pb
from dfl.proto import fl_pb2_grpc as rpc
from dfl.runs import Run

log = logging.getLogger("dfl.coord")
GRPC_OPTIONS = [("grpc.max_send_message_length", 64 << 20), ("grpc.max_receive_message_length", 64 << 20)]


@dataclass
class ClientRec:
    client_id: str
    n_samples: int
    last_seen: float
    queue: asyncio.Queue | None = None


@dataclass
class RoundTrack:
    """Leader-local bookkeeping for the open round. Never consulted for safety decisions."""

    round_id: int
    opened_at: float
    arrivals: dict[str, float] = field(default_factory=dict)  # seconds since open, accepted only
    late: set[str] = field(default_factory=set)
    bytes_down: int = 0
    bytes_up: int = 0
    ctrl_bytes: int = 0
    all_in: asyncio.Event = field(default_factory=asyncio.Event)


class Coordinator(rpc.CoordinatorServicer):
    def __init__(self, cfg: dict, rlog: ReplicatedLog, node_id: str = "coord-1"):
        self.cfg = cfg
        self.dcfg = cfg["deploy"]
        self.rlog = rlog
        self.node_id = node_id
        self.cfg_hash = config_hash(cfg)
        self.seed = int(cfg["seed"])
        self.k = int(cfg["round"]["min_participants"])
        self.clients: dict[str, ClientRec] = {}
        self.blobs = BlobPool(self.dcfg["blobs"])
        self.submit_lock = asyncio.Lock()
        self.track: RoundTrack | None = None
        self.policy = DeadlinePolicy(cfg["round"]["deadline"])
        self.aggregator = build_aggregator(cfg["aggregation"])
        self.selector = SELECTORS[cfg["round"]["selector"]]()
        self.joined = asyncio.Event()
        self.finished = asyncio.Event()
        self.audit = None  # opened in drive(), inside the run directory
        self.submit_counts: dict[str, int] = {}

        set_global_determinism(self.seed)
        self.ds = load_dataset(cfg["dataset"]["name"])
        self.split_digest = split_for_run(cfg, self.ds.y_train.numpy()).digest()
        self.trainer = SGDTrainer(cfg["train"], self.ds.input_shape[0], self.ds.num_classes,
                                  self.dcfg["coordinator_device"])

    # ================================================================== helpers
    @property
    def sm(self):
        return self.rlog.sm

    def _fence(self, round_id: int) -> pb.Fence:
        return pb.Fence(term=self.rlog.term, round_id=round_id)

    def _not_leader(self) -> pb.Ack:
        return pb.Ack(status=pb.NOT_LEADER, leader_hint=self.rlog.leader_hint)

    async def _propose(self, **kw) -> int:
        return await self.rlog.propose(pb.RoundCommand(**kw))

    def _send(self, client_ids, event: pb.CoordinatorEvent) -> None:
        size = event.ByteSize()
        for cid in client_ids:
            rec = self.clients.get(cid)
            if rec and rec.queue is not None:
                rec.queue.put_nowait(event)
                if self.track:
                    self.track.ctrl_bytes += size

    # ================================================================== RPCs
    async def Join(self, request, context):  # noqa: N802
        if not self.rlog.is_leader:
            return pb.JoinReply(ack=self._not_leader())
        rec = self.clients.get(request.client_id)
        if rec is None:
            self.clients[request.client_id] = ClientRec(request.client_id, request.n_samples,
                                                        time.monotonic())
            log.info("join %s (n=%d), %d clients", request.client_id, request.n_samples, len(self.clients))
        else:
            rec.n_samples, rec.last_seen = request.n_samples, time.monotonic()
        if len(self.clients) >= int(self.cfg["clients"]["n"]):
            self.joined.set()
        return pb.JoinReply(ack=pb.Ack(status=pb.ACCEPTED), term=self.rlog.term, config_hash=self.cfg_hash)

    async def Subscribe(self, request, context):  # noqa: N802
        rec = self.clients.get(request.client_id)
        if rec is None or not self.rlog.is_leader:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "join first, at the leader")
        q: asyncio.Queue = asyncio.Queue()
        rec.queue = q  # a re-subscribe replaces the old stream
        open_r = self.sm.open_round()
        if open_r and request.client_id in open_r.cohort and open_r.phase == Phase.COLLECTING:
            q.put_nowait(self._round_start_event(open_r))  # a reconnecting client catches up
        while True:
            ev = await q.get()
            if ev is None:
                return
            yield ev
            if ev.WhichOneof("event") == "finished":
                return

    async def Heartbeat(self, request, context):  # noqa: N802
        rec = self.clients.get(request.client_id)
        if rec:
            rec.last_seen = time.monotonic()
        open_r = self.sm.open_round()
        return pb.HeartbeatReply(ack=pb.Ack(status=pb.ACCEPTED if self.rlog.is_leader else pb.NOT_LEADER),
                                 term=self.rlog.term, open_round_id=open_r.round_id if open_r else 0)

    async def SubmitUpdate(self, request, context):  # noqa: N802
        reply = await self._submit(request)
        if self.track and request.fence.round_id == self.track.round_id:
            self.track.ctrl_bytes += request.ByteSize() + reply.ByteSize()
        status = pb.Status.Name(reply.ack.status)
        self.submit_counts[status] = self.submit_counts.get(status, 0) + 1
        if self.audit is not None:  # every submission and its outcome; read by checkers C2 and C5
            open_r = self.sm.open_round()
            self.audit.write(json.dumps({
                "t": time.time(), "term": self.rlog.term, "fence_term": request.fence.term,
                "round_id": request.fence.round_id, "open_round": open_r.round_id if open_r else None,
                "client_id": request.client_id, "update_hash": request.update_hash,
                "n_samples": request.n_samples, "weight": request.weight, "status": status,
                "detail": reply.ack.detail}) + "\n")
            self.audit.flush()
        return reply

    async def _submit(self, req: pb.SubmitUpdateRequest) -> pb.SubmitAck:
        def ack(status, detail=""):
            return pb.SubmitAck(ack=pb.Ack(status=status, detail=detail),
                                fence=self._fence(req.fence.round_id))

        if not self.rlog.is_leader:
            return pb.SubmitAck(ack=self._not_leader())
        if req.fence.term < self.rlog.term:
            return ack(pb.REJECTED_STALE_TERM, f"term {req.fence.term} < {self.rlog.term}")
        if not await asyncio.to_thread(self.blobs.has, req.update_hash):  # outside the lock
            return ack(pb.REJECTED_BAD_HASH, "update blob not in the blob store")

        async with self.submit_lock:
            r = self.sm.open_round()
            track = self.track
            # Traffic and late arrivals are attributed to the round window in which they reach
            # the leader, so a straggler's late upload shows up in the round it actually loads.
            # The audit log keeps the fenced round id of every submission.
            if track:
                track.bytes_down += req.bytes_down
                track.bytes_up += req.bytes_up
            if r is None or r.round_id != req.fence.round_id or r.phase != Phase.COLLECTING \
                    or time.time() * 1000 > r.deadline_unix_ms:
                if track:
                    track.late.add(f"{req.client_id}@{req.fence.round_id}")
                return ack(pb.REJECTED_LATE, "round closed or deadline passed")
            if req.client_id not in r.cohort:
                return ack(pb.REJECTED_NOT_IN_COHORT)
            prev = r.accepted.get(req.client_id)
            if prev is not None:
                if prev.update_hash == req.update_hash:
                    return ack(pb.DUPLICATE)
                return ack(pb.REJECTED_CONFLICT, "different update already accepted this round")
            expected_w = float(req.n_samples) if self.cfg["aggregation"]["weighting"] == "samples" else 1.0
            if abs(req.weight - expected_w) > 1e-9:
                return ack(pb.REJECTED_CONFLICT, f"weight {req.weight} != policy {expected_w}")
            try:
                await self._propose(accept=pb.UpdateAccepted(
                    round_id=r.round_id, client_id=req.client_id, update_hash=req.update_hash,
                    n_samples=req.n_samples, weight=req.weight))
            except NotLeader:
                return pb.SubmitAck(ack=self._not_leader())
            if track:
                track.arrivals[req.client_id] = time.monotonic() - track.opened_at
                if self.dcfg["early_close"] and len(r.accepted) == len(r.cohort):
                    track.all_in.set()
            return ack(pb.ACCEPTED)

    async def AdvertiseKeys(self, request, context):  # noqa: N802
        return pb.Ack(status=pb.STATUS_UNSPECIFIED, detail="secure aggregation not enabled")

    async def ShareKeys(self, request, context):  # noqa: N802
        return pb.Ack(status=pb.STATUS_UNSPECIFIED, detail="secure aggregation not enabled")

    async def Unmask(self, request, context):  # noqa: N802
        return pb.Ack(status=pb.STATUS_UNSPECIFIED, detail="secure aggregation not enabled")

    async def GetStatus(self, request, context):  # noqa: N802
        r = self.sm.open_round()
        return pb.StatusReply(node_id=self.node_id, role="leader" if self.rlog.is_leader else "follower",
                              term=self.rlog.term, leader_id=self.node_id, commit_index=self.sm.applied_index,
                              open_round_id=r.round_id if r else 0, round_phase=r.phase.value if r else "",
                              model_hash=self.sm.model_hash)

    # ================================================================== round driver
    def _round_start_event(self, r) -> pb.CoordinatorEvent:
        return pb.CoordinatorEvent(round_start=pb.RoundStart(
            fence=self._fence(r.round_id), model_hash=r.base_model_hash, cohort=r.cohort,
            deadline_unix_ms=r.deadline_unix_ms, config_hash=self.cfg_hash, secagg=False))

    async def _wait_until(self, deadline_unix_ms: int, event: asyncio.Event) -> None:
        timeout = max(0.0, deadline_unix_ms / 1000 - time.time())
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(event.wait(), timeout)

    async def drive(self, run: Run) -> None:
        dc = self.dcfg
        self.audit = (run.dir / "submissions.jsonl").open("a", encoding="utf-8")
        log.info("waiting for %s clients (term %d)", self.cfg["clients"]["n"], self.rlog.term)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self.joined.wait(), float(dc["start_timeout_s"]))
        if len(self.clients) < self.k:
            raise RuntimeError(f"only {len(self.clients)} clients joined, need K={self.k}")

        # Recovery after a restart: an interrupted round is aborted and reopened under a new id.
        stale = self.sm.open_round()
        if stale is not None:
            await self._propose(aborted=pb.Aborted(round_id=stale.round_id, reason="coordinator restart"))

        if self.sm.model_hash:
            model = bytes_to_vector(await asyncio.to_thread(self.blobs.get, self.sm.model_hash))
            base_hash = self.sm.model_hash
        else:
            model = self.trainer.init_model(self.seed).cpu()
            base_hash, _ = await asyncio.to_thread(self.blobs.put, vector_to_bytes(model), "model")

        target = int(self.cfg["rounds"])
        t_start = time.monotonic()
        cum_bytes = 0
        attempts = 0
        while self.sm.committed_rounds < target:
            attempts += 1
            if attempts > 4 * target:
                raise RuntimeError("too many aborted rounds")
            row, model, base_hash = await self._one_round(model, base_hash)
            cum_bytes += row["bytes_down"] + row["bytes_up"]
            row["cum_bytes"] = cum_bytes
            row["wall_clock_s"] = time.monotonic() - t_start
            run.log(row)
            log.info("round %d %s accepted=%d/%d late=%d acc=%s", row["round_id"], row["outcome"],
                     row["accepted"], row["cohort"], row["late"], row.get("test_acc", "-"))

        done = pb.CoordinatorEvent(finished=pb.TrainingFinished(
            fence=self._fence(self.sm.next_round_id), model_hash=self.sm.model_hash,
            committed_rounds=self.sm.committed_rounds))
        self._send(list(self.clients), done)
        final = self.trainer.evaluate(model, self.ds.x_test, self.ds.y_test)
        run.finish(final_test_acc=final["accuracy"], final_test_loss=final["loss"],
                   final_model_sha256=tensor_hash(model), final_model_blob=self.sm.model_hash,
                   committed=self.sm.committed_rounds, attempts=attempts, term=self.rlog.term,
                   rejected_log_entries=len(self.sm.rejected), submissions=self.submit_counts)
        self.audit.close()
        self.finished.set()

    async def _one_round(self, model, base_hash):
        cfg = self.cfg
        r_id = self.sm.next_round_id
        now = time.monotonic()
        dead_after = float(self.dcfg["dead_after_s"])
        infos = [ClientInfo(c.client_id, c.n_samples, alive=now - c.last_seen < dead_after)
                 for c in self.clients.values()]
        size = cohort_size(cfg["round"], sum(i.alive for i in infos))
        cohort = self.selector.select(infos, size, rng(self.seed, "select", r_id))

        T = self.policy.deadline()
        opened_wall = time.time()
        self.track = track = RoundTrack(r_id, time.monotonic())
        await self._propose(open=pb.OpenRound(
            round_id=r_id, base_model_hash=base_hash, cohort=cohort,
            deadline_unix_ms=int((opened_wall + T) * 1000), config_hash=self.cfg_hash, secagg=False))
        r = self.sm.rounds[r_id]
        self._send(cohort, self._round_start_event(r))

        await self._wait_until(r.deadline_unix_ms, track.all_in)
        extended = False
        if len(r.accepted) < self.k:
            extended = True
            ext = float(cfg["round"]["deadline"]["extension_frac"])
            new_deadline = int((opened_wall + T * (1 + ext)) * 1000)
            await self._propose(extend=pb.DeadlineExtended(round_id=r_id, deadline_unix_ms=new_deadline))
            await self._wait_until(r.deadline_unix_ms, track.all_in)

        async with self.submit_lock:  # nothing is accepted after this point
            accepted = dict(r.accepted)
            closing_phase_ok = r.phase == Phase.COLLECTING
        round_time = time.monotonic() - track.opened_at
        self.policy.observe(list(track.arrivals.values()))

        row = {"round_id": r_id, "cohort": len(cohort), "accepted": len(accepted),
               "late": len(track.late),  # REJECTED_LATE received during this round's window
               "missing": len(cohort) - len(accepted),  # cohort members with nothing accepted
               "deadline_s": T, "extended": extended, "round_time_s": round_time}

        if len(accepted) < self.k or not closing_phase_ok:
            await self._propose(aborted=pb.Aborted(round_id=r_id, reason=f"{len(accepted)} < K={self.k}"))
            self._send(cohort, pb.CoordinatorEvent(round_aborted=pb.RoundAborted(
                fence=self._fence(r_id), reason="fewer than K accepted")))
            row.update(outcome="abort", bytes_down=track.bytes_down, bytes_up=track.bytes_up,
                       ctrl_bytes=track.ctrl_bytes)
            return row, model, base_hash

        # Aggregate deterministically from the logged accepted set, in sorted client order.
        inputs = []
        for cid in sorted(accepted):
            a = accepted[cid]
            vec = bytes_to_vector(await asyncio.to_thread(self.blobs.get, a.update_hash))
            inputs.append(WeightedInput(cid, vec, a.weight))
        ctx = RoundContext(r_id, self.seed, model, cfg, min_participants=self.k)
        agg = self.aggregator.aggregate(inputs, ctx)
        new_model = model + float(cfg["aggregation"]["server_lr"]) * agg
        result_hash, _ = await asyncio.to_thread(self.blobs.put, vector_to_bytes(agg), "aggregate")
        model_hash, _ = await asyncio.to_thread(self.blobs.put, vector_to_bytes(new_model), "model")
        await self._propose(aggregated=pb.Aggregated(round_id=r_id, result_hash=result_hash,
                                                     accepted_set_hash=r.accepted_set_digest()))
        await self._propose(committed=pb.Committed(round_id=r_id, model_hash=model_hash,
                                                   accepted_count=len(accepted)))
        self._send(cohort, pb.CoordinatorEvent(round_committed=pb.RoundCommitted(
            fence=self._fence(r_id), model_hash=model_hash, accepted_count=len(accepted),
            bytes_in=track.bytes_up, bytes_out=track.bytes_down)))

        row.update(outcome="commit", committed_round=self.sm.committed_rounds,
                   bytes_down=track.bytes_down, bytes_up=track.bytes_up, ctrl_bytes=track.ctrl_bytes,
                   model_sha256=tensor_hash(new_model), model_blob=model_hash, result_blob=result_hash)
        every = int(cfg["eval"]["every"])
        if self.sm.committed_rounds % every == 0 or self.sm.committed_rounds == int(cfg["rounds"]):
            m = await asyncio.to_thread(self.trainer.evaluate, new_model, self.ds.x_test, self.ds.y_test)
            row.update(test_loss=m["loss"], test_acc=m["accuracy"])
        return row, new_model, model_hash


async def serve(cfg: dict, port: int, state_dir: Path) -> str:
    rlog = LocalLog(state_dir / "coordinator")
    coord = Coordinator(cfg, rlog)
    server = grpc.aio.server(options=GRPC_OPTIONS)
    rpc.add_CoordinatorServicer_to_server(coord, server)
    server.add_insecure_port(f"0.0.0.0:{port}")
    await server.start()
    run = Run(cfg)
    run.meta.update(mode="deployment", n_params=int(coord.trainer.init_model(0).numel()),
                    split_sha256=coord.split_digest, node_id=coord.node_id)
    log.info("coordinator on :%d term=%d run=%s", port, rlog.term, run.run_id)
    try:
        await coord.drive(run)
        await asyncio.sleep(1.0)  # let the Finished events drain
    finally:
        await server.stop(grace=2.0)
    print(f"run {run.run_id}: final acc {run.meta.get('final_test_acc', float('nan')):.4f}  -> {run.dir}",
          flush=True)
    return run.run_id


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = load_config(a.config, a.overrides)  # must hash identically on every process
    port = int(cfg["deploy"]["coordinator"].rsplit(":", 1)[1])
    state_dir = Path(a.state_dir or cfg["deploy"]["state_dir"])
    asyncio.run(serve(cfg, port, state_dir))


if __name__ == "__main__":
    main(sys.argv[1:])
