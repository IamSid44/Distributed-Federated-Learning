"""The coordinator: drives rounds and serves clients over gRPC.

    single node:  python -m dfl.coordinator.server --config CFG [key=value ...]
    replicated:   python -m dfl.coordinator.server --config CFG --node-id r0 --run-dir DIR [...]
                  (with deploy.replicas listing every replica's client and Raft address)

Every round transition is proposed to the replicated log and acted on only
after it commits (section 6). Every replica runs this process; only the Raft
leader drives rounds and serves clients, the others answer NOT_LEADER with a
hint. A replica that becomes leader first waits for its own no-op to commit
and apply (so it sees everything earlier leaders committed), then resumes from
the log: an open round keeps collecting until its logged deadline; an AGGREGATED
round is committed from the logged aggregate blob (a recompute only verifies it).

Failpoints (config `chaos.failpoints`, a list of {round, point}) make the
leader exit abruptly at an exact point of an exact round, once per run. Before
exiting, the leader commits a ChaosMark, so every replica knows it has fired and
no later leader fires it again. They drive experiment E5. Points, in round
order: before_open, after_open, keys (SecAgg), collecting, after_deadline,
unmasking (SecAgg), after_aggregated, after_committed. Every point also emits a `phase` event
(armed or not), which the chaos engine's `at_phase` trigger and the dashboard wait for.

Async FedBuff (config `async.enabled`): every live client is in every round's cohort and trains
back to back; a round closes once `async.buffer` updates are in (later ones are REJECTED_LATE,
"buffer full", and go to the next round) or after `async.max_wait_s`. Each update carries the
round it was trained from (`base_round`, logged with the accept); the leader, not the client,
scales it by s(tau) = (1 + tau)^-staleness_exponent with tau the rounds committed since then, so
an honest base round cannot be paired with a skipped discount and every replica recomputes the
same aggregate. The base round itself is the client's claim, bounded by the open round.

Workloads (`workload: vision | fedlora`, dfl.workloads) choose the trainer and test set; a
Byzantine deployment (`attack.*`) adds the backdoor success rate (`asr`) to the metrics rows.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import grpc

from dfl.blobstore.pool import BlobPool, BlobUnavailable
from dfl.common.hashing import tensor_hash
from dfl.common.seeds import rng, set_global_determinism
from dfl.common.serialize import bytes_to_vector, load_vector, vector_to_bytes
from dfl.config import config_hash, load_config
from dfl.coordinator import secagg_leader
from dfl.coordinator.log import CommandRejected, LocalLog, NotLeader, ProposeTimeout, ReplicatedLog
from dfl.coordinator.secagg_leader import SecAggLeaderMixin, secagg_groups_for
from dfl.coordinator.state import Accepted, Phase, RoundState, accepted_set_hash
from dfl.core.round_policy import DeadlinePolicy, cohort_size, round_arrivals
from dfl.interfaces import ClientInfo, RoundContext, WeightedInput
from dfl.obs import emit
from dfl.plugins.aggregators import build_aggregator
from dfl.plugins.attacks import build_attack, malicious_indices, triggered_test_set
from dfl.plugins.selectors import SELECTORS
from dfl.proto import fl_pb2 as pb
from dfl.proto import fl_pb2_grpc as rpc
from dfl.runs import Run

log = logging.getLogger("dfl.coord")
GRPC_OPTIONS = [("grpc.max_send_message_length", 64 << 20), ("grpc.max_receive_message_length", 64 << 20)]
FAILPOINTS = ("before_open", "after_open", "keys", "collecting", "after_deadline", "unmasking",
              "after_aggregated", "after_committed")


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
    closed: bool = False  # set under submit_lock when collection ends; later submits are LATE (B4)


class Coordinator(SecAggLeaderMixin, rpc.CoordinatorServicer):
    def __init__(self, cfg: dict, rlog: ReplicatedLog, run: Run, node_id: str = "coord-1"):
        self.cfg = cfg
        self.dcfg = cfg["deploy"]
        self.rlog = rlog
        self.run = run
        self.node_id = node_id
        self.cfg_hash = config_hash(cfg)
        self.seed = int(cfg["seed"])
        self.k = int(cfg["round"]["min_participants"])
        self.target = int(cfg["rounds"])
        self.clients: dict[str, ClientRec] = {}
        self.blobs = BlobPool(self.dcfg["blobs"])
        self.submit_lock = asyncio.Lock()
        self.track: RoundTrack | None = None
        self.policy = DeadlinePolicy(cfg["round"]["deadline"])
        self.aggregator = build_aggregator(cfg["aggregation"])
        self.selector = SELECTORS[cfg["round"]["selector"]]()
        self.joined = asyncio.Event()
        self.audit = (run.dir / "submissions.jsonl").open("a", encoding="utf-8")
        self.events = (run.dir / "coordinator_events.jsonl").open("a", encoding="utf-8")
        self.submit_counts: dict[str, int] = {}
        fps = (cfg.get("chaos") or {}).get("failpoints", [])
        self.failpoints = {(int(f["round"]), f["point"]) for f in fps}
        self.t_start = time.monotonic()
        self.cum_bytes = 0
        self.attempts = 0
        self.ready_term = -1  # term in which this replica finished wait_ready and drives rounds
        self.lead_started = time.monotonic()  # when this replica last started driving rounds
        self.async_mode = bool(cfg["async"]["enabled"])
        self.buffer = int(cfg["async"]["buffer"])

        set_global_determinism(self.seed)
        from dfl.workloads import server_workload  # its fedlora imports are lazy: vision needs none

        self.trainer, self.x_test, self.y_test, self.split_digest = server_workload(cfg)
        self.asr_set = self._asr_set()

    def _asr_set(self):
        """Triggered test images labelled with the backdoor target, when a backdoor runs (else None)."""
        cfg = self.cfg
        n = int(cfg["clients"]["n"])
        bad = malicious_indices(cfg["attack"], n, self.seed)
        if self.x_test is None or not bad:
            return None
        attack = build_attack(cfg["attack"], n, len(bad), int(self.y_test.max()) + 1)
        if attack is None or not hasattr(attack, "target"):
            return None
        return triggered_test_set(self.x_test, self.y_test, attack, float(self.x_test.max()))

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

    @property
    def serving(self) -> bool:
        """Leader that has caught up with the log in its current term (B3)."""
        return self.rlog.is_leader and self.ready_term == self.rlog.term

    def _event(self, event: str, **kw) -> None:
        """Leadership and failpoint events; E5 reads failover timing from these."""
        rec = {"t": time.time(), "node": self.node_id, "term": self.rlog.term, "event": event, **kw}
        self.events.write(json.dumps(rec) + "\n")
        self.events.flush()
        emit.emit("coord", **rec)

    async def _failpoint(self, round_id: int, point: str) -> None:
        """Exit abruptly at (round, point) if armed, once per run across all replicas: the
        ChaosMark commits first, so a restarted or new leader sees it has fired. A replica
        that cannot commit it (no longer leader) does not fire."""
        if isinstance(round_id, str):  # tolerate the old (point, round_id) argument order
            round_id, point = point, round_id
        self._event("phase", round_id=int(round_id), point=point)  # chaos `at_phase` and the dashboard
        key = (int(round_id), point)
        if key not in self.failpoints or key in self.sm.fired:
            return
        try:
            await self._propose(chaos=pb.ChaosMark(round_id=key[0], point=point, node=self.node_id))
        except (NotLeader, ProposeTimeout, CommandRejected) as e:
            self._event("failpoint_skipped", round_id=key[0], point=point, error=type(e).__name__)
            return
        self._event("failpoint", round_id=key[0], point=point)
        log.warning("failpoint %s at round %d: exiting", point, key[0])
        emit.emit("obs", **emit.stats())
        emit.flush(0.5)
        os._exit(137)

    def _drop_clients(self) -> None:
        """On losing leadership, end every client stream so clients go find the new leader."""
        for rec in self.clients.values():
            if rec.queue is not None:
                rec.queue.put_nowait(None)
        self.clients.clear()
        self.joined.clear()
        self.track = None

    # ================================================================== RPCs
    async def Join(self, request, context):  # noqa: N802
        if not self.rlog.is_leader:
            return pb.JoinReply(ack=self._not_leader(), term=self.rlog.term)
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
        if open_r and request.client_id in open_r.cohort and open_r.phase in (Phase.KEYS, Phase.COLLECTING):
            q.put_nowait(self._round_start_for(open_r, request.client_id))  # a reconnecting client catches up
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
        ack = pb.Ack(status=pb.ACCEPTED) if self.rlog.is_leader else self._not_leader()
        return pb.HeartbeatReply(ack=ack,
                                 term=self.rlog.term, open_round_id=open_r.round_id if open_r else 0)

    async def SubmitUpdate(self, request, context):  # noqa: N802
        reply = await self._submit(request)
        if self.track and request.fence.round_id == self.track.round_id:
            self.track.ctrl_bytes += request.ByteSize() + reply.ByteSize()
        status = pb.Status.Name(reply.ack.status)
        self.submit_counts[status] = self.submit_counts.get(status, 0) + 1
        open_r = self.sm.open_round()
        rec = {  # every submission and its outcome; read by checkers C2, C5
            "t": time.time(), "node": self.node_id, "term": self.rlog.term, "fence_term": request.fence.term,
            "round_id": request.fence.round_id, "open_round": open_r.round_id if open_r else None,
            "client_id": request.client_id, "update_hash": request.update_hash,
            "n_samples": request.n_samples, "weight": request.weight, "status": status,
            "detail": reply.ack.detail}
        self.audit.write(json.dumps(rec) + "\n")
        self.audit.flush()
        emit.emit("audit", **rec)
        return reply

    async def _submit(self, req: pb.SubmitUpdateRequest) -> pb.SubmitAck:
        def ack(status, detail=""):
            return pb.SubmitAck(ack=pb.Ack(status=status, detail=detail),
                                fence=self._fence(req.fence.round_id))

        if not self.serving:  # a new leader answers only once it has caught up with the log (B3)
            return pb.SubmitAck(ack=self._not_leader())
        if req.fence.term < self.rlog.term:
            # A client fenced by an older leader's term. If the round is still open it may
            # resubmit after it has seen RoundStart from this leader.
            return ack(pb.REJECTED_STALE_TERM, f"term {req.fence.term} < {self.rlog.term}")
        if not await asyncio.to_thread(self.blobs.has, req.update_hash):  # outside the lock
            return ack(pb.REJECTED_BAD_HASH, "update blob not in the blob store")

        async with self.submit_lock:
            r = self.sm.open_round()
            track = self.track
            # Traffic and late arrivals are attributed to the round window in which they reach
            # the leader; the audit log keeps the fenced round id of every submission.
            if track:
                track.bytes_down += req.bytes_down
                track.bytes_up += req.bytes_up
            closed = track is not None and track.round_id == req.fence.round_id and track.closed
            if r is None or r.round_id != req.fence.round_id or r.phase != Phase.COLLECTING \
                    or closed or time.time() * 1000 > r.deadline_unix_ms:
                if track:
                    track.late.add(f"{req.client_id}@{req.fence.round_id}")
                return ack(pb.REJECTED_LATE, "round closed or deadline passed")
            if self.async_mode and len(r.accepted) >= self.buffer and req.client_id not in r.accepted:
                # The buffer is full: the leader may already be closing the round, so a later
                # update would be logged but not aggregated. The client offers it to the next round.
                if track:
                    track.late.add(f"{req.client_id}@{req.fence.round_id}")
                return ack(pb.REJECTED_LATE, "buffer full; submit to the next round")
            if req.client_id not in r.cohort:
                return ack(pb.REJECTED_NOT_IN_COHORT)
            if r.secagg:
                gid = r.group_of(req.client_id)
                if not req.masked or req.client_id not in (r.groups[gid]["key_holders"] or []):
                    return ack(pb.REJECTED_NOT_IN_COHORT, "not a key holder of its SecAgg group")
            prev = r.accepted.get(req.client_id)
            if prev is not None:
                if prev.update_hash == req.update_hash:
                    return ack(pb.DUPLICATE)
                return ack(pb.REJECTED_CONFLICT, "different update already accepted this round")
            if self.async_mode and req.base_round > r.round_id:  # trained on a model not yet published
                return ack(pb.REJECTED_CONFLICT, f"base round {req.base_round} > open round {r.round_id}")
            expected_w = self._expected_weight(req.n_samples, r.secagg)
            if abs(req.weight - expected_w) > 1e-9:
                return ack(pb.REJECTED_CONFLICT, f"weight {req.weight} != policy {expected_w}")
            try:
                await self._propose(accept=pb.UpdateAccepted(
                    round_id=r.round_id, client_id=req.client_id, update_hash=req.update_hash,
                    n_samples=req.n_samples, weight=req.weight, arrival_ms=int(time.time() * 1000),
                    base_round=req.base_round if self.async_mode else 0))
            except NotLeader:
                return pb.SubmitAck(ack=self._not_leader())
            except ProposeTimeout:  # outcome unknown: the client keeps it and resubmits (DUPLICATE if it landed)
                return pb.SubmitAck(ack=pb.Ack(status=pb.NOT_LEADER, leader_hint=self.rlog.leader_hint,
                                               detail="proposal timed out; resubmit"))
            except CommandRejected as e:  # in the log as a no-op: a definite rejection (B1)
                return ack(self._rejection_status(e.reason), e.reason)
            await self._failpoint(r.round_id, "collecting")
            if track:
                track.arrivals[req.client_id] = time.monotonic() - track.opened_at
                if self.async_mode and len(r.accepted) >= self.buffer:  # the buffer is full
                    track.all_in.set()
                elif self.dcfg["early_close"] and len(r.accepted) == len(self._expected_inputs(r)):
                    track.all_in.set()
            return ack(pb.ACCEPTED)

    @staticmethod
    def _rejection_status(reason: str) -> int:
        """Map a state-machine rejection of an accept to the status the client acts on."""
        if "already accepted" in reason:
            return pb.REJECTED_CONFLICT
        if "not in cohort" in reason or "key holder" in reason:
            return pb.REJECTED_NOT_IN_COHORT
        return pb.REJECTED_LATE

    async def Unmask(self, request, context):  # noqa: N802
        """B7: an unmask response fenced by an older term is refused before it reaches SecAgg."""
        if not self.serving:  # as the mixin answers a non-leader; a new leader re-sends its requests
            return pb.Ack(status=pb.REJECTED_LATE, leader_hint=self.rlog.leader_hint)
        if request.fence.term < self.rlog.term:
            return pb.Ack(status=pb.REJECTED_STALE_TERM, detail=f"term {request.fence.term} < {self.rlog.term}")
        return await super().Unmask(request, context)

    def _expected_weight(self, n_samples: int, secagg: bool) -> float:
        """The aggregation weight a client must report. Under SecAgg it is scaled to <= 1 so
        that w * delta stays inside the fixed-point range of a masked group sum. One expression,
        shared with the clients and run_flat (dfl.workloads), so the floats agree exactly."""
        from dfl.workloads import expected_weight

        return expected_weight(self.cfg, n_samples, secagg)

    @staticmethod
    def _expected_inputs(r: RoundState) -> set[str]:
        if not r.secagg:
            return set(r.cohort)
        return {c for g in r.groups.values() for c in (g["key_holders"] or [])}

    async def GetStatus(self, request, context):  # noqa: N802
        r = self.sm.open_round()
        leader = getattr(getattr(self.rlog, "core", None), "leader_id", None) or \
            (self.node_id if self.rlog.is_leader else "")
        return pb.StatusReply(node_id=self.node_id, role="leader" if self.rlog.is_leader else "follower",
                              term=self.rlog.term, leader_id=leader, commit_index=self.sm.applied_index,
                              open_round_id=r.round_id if r else 0, round_phase=r.phase.value if r else "",
                              model_hash=self.sm.model_hash)

    # ================================================================== leadership
    async def lead(self) -> None:
        """Runs on every replica: drive rounds while leader, stand by otherwise, stop when the
        log says training is complete."""
        rejections = 0
        while self.sm.committed_rounds < self.target:
            if not self.rlog.is_leader:
                self.ready_term = -1
                await asyncio.sleep(0.05)
                continue
            try:
                await self.rlog.wait_ready()  # B3: see every entry earlier leaders committed
                self.ready_term = self.rlog.term
                self._event("became_leader", committed=self.sm.committed_rounds)
                self.lead_started = time.monotonic()
                log.info("%s is leader (term %d), committed %d", self.node_id, self.rlog.term,
                         self.sm.committed_rounds)
                await self._drive_while_leader()
            except NotLeader:
                self._event("lost_leadership")
                log.warning("%s lost leadership", self.node_id)
                self.ready_term = -1
                self._drop_clients()
            except ProposeTimeout as e:
                # The entry may still commit: start over from whatever the log says.
                self._event("propose_timeout", index=e.index)
                log.warning("%s: proposal %d timed out; re-reading the log", self.node_id, e.index)
                self.ready_term = -1
                self._drop_clients()
            except CommandRejected as e:
                # B1: a transition the state machine refused changed nothing. Never act on it:
                # abort the open round (if any) and drive again from the log.
                rejections += 1
                self._event("command_rejected", index=e.index, reason=e.reason)
                log.error("%s: entry %d rejected: %s", self.node_id, e.index, e.reason)
                if rejections > 10:
                    raise RuntimeError(f"too many rejected proposals; last: {e.reason}") from e
                open_r = self.sm.open_round()
                if open_r is not None:
                    with contextlib.suppress(NotLeader, ProposeTimeout, CommandRejected):
                        await self._propose(aborted=pb.Aborted(round_id=open_r.round_id,
                                                               reason=f"rejected entry: {e.reason}"))
                        self._send(open_r.cohort, pb.CoordinatorEvent(round_aborted=pb.RoundAborted(
                            fence=self._fence(open_r.round_id), reason="rejected entry")))
                self.track = None
        # Training is complete in the log. Exactly one replica writes the final report: the
        # leader. If the last leader died right after the final commit, wait for the election.
        for _ in range(100):
            if self.rlog.is_leader:
                await self._finish()
                return
            leader = getattr(getattr(self.rlog, "core", None), "leader_id", None)
            if leader and leader != self.node_id:
                return
            await asyncio.sleep(0.05)

    async def _drive_while_leader(self) -> None:
        """Drive rounds, but stop the moment this replica stops serving (deposed, or re-elected in a
        newer term it has not caught up with). Otherwise a deposed leader would sit in a collection
        window until its next proposal fails, still answering clients while the new leader waits for
        them. Cancelling is safe: the round's state is in the log and the next leader resumes it."""
        drive = asyncio.create_task(self._drive())

        async def watch() -> None:
            while self.serving:
                await asyncio.sleep(0.05)

        watcher = asyncio.create_task(watch())
        try:
            done, _ = await asyncio.wait({drive, watcher}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            drive.cancel()
            watcher.cancel()
            raise
        if drive in done:
            watcher.cancel()
            drive.result()  # re-raises NotLeader, ProposeTimeout, CommandRejected, ...
            return
        drive.cancel()
        with contextlib.suppress(asyncio.CancelledError, NotLeader, ProposeTimeout, CommandRejected):
            await drive
        raise NotLeader(self.rlog.leader_hint)

    async def _await_rejoin(self) -> None:
        """Clients learn of a new leader only when their stream to the old one breaks, and re-join
        a little later. Early in a leader's tenure (up to 2 * dead_after_s after it started driving),
        wait for the clients that contributed to the last committed round, so a leader change by
        itself neither shrinks nor empties the next cohort."""
        done = [r for r in self.sm.rounds.values() if r.phase == Phase.COMMITTED]
        if not done:
            return
        expected = set(max(done, key=lambda r: r.round_id).accepted)
        dead_after = float(self.dcfg["dead_after_s"])
        end = self.lead_started + 2 * dead_after
        while time.monotonic() < end:
            now = time.monotonic()
            if expected <= {c.client_id for c in self.clients.values() if now - c.last_seen < dead_after}:
                return
            await asyncio.sleep(0.1)

    async def _await_clients(self) -> None:
        fresh = not self.sm.rounds  # no round opened yet: the run is just starting
        wait = float(self.dcfg["start_timeout_s"]) if fresh else 2 * float(self.dcfg["dead_after_s"])
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self.joined.wait(), wait)
        if len(self.clients) < self.k and fresh:
            raise RuntimeError(f"only {len(self.clients)} clients joined, need K={self.k}")

    def _backfill_rows(self) -> None:
        """A leader that died between committing a round and logging its row leaves a gap in
        metrics.jsonl. The log is the truth, so the next leader writes the missing rows from it."""
        path = self.run.dir / "metrics.jsonl"
        logged = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    logged.add(json.loads(line)["round_id"])
        for rid, r in sorted(self.sm.rounds.items()):
            if rid in logged or not r.closed:
                continue
            row = {"round_id": rid, "outcome": "commit" if r.phase == Phase.COMMITTED else "abort",
                   "cohort": len(r.cohort), "accepted": len(r.accepted), "backfilled_by": self.node_id,
                   "term": self.rlog.term, "model_blob": r.model_hash, "result_blob": r.result_hash}
            self.run.log(row)
            self._event("backfilled_row", round_id=rid)

    async def _drive(self) -> None:
        self.policy.rebuild(self.sm)  # B6: the deadline history of every round closed so far
        self._backfill_rows()
        await self._await_clients()
        model, base_hash = await self._current_model()
        open_r = self.sm.open_round()
        if open_r is not None:
            model, base_hash = await self._resume(open_r, model, base_hash)
        while self.sm.committed_rounds < self.target:
            self.attempts += 1
            if self.attempts > 4 * self.target:
                raise RuntimeError("too many aborted rounds")
            model, base_hash = await self._one_round(model, base_hash)

    async def _current_model(self):
        if self.sm.model_hash:
            return bytes_to_vector(await asyncio.to_thread(self.blobs.get, self.sm.model_hash)), \
                self.sm.model_hash
        init = (self.cfg.get("init") or {}).get("model_path")
        if init:  # a pre-trained checkpoint (the demo acts start from one); same file on every replica
            model = (await asyncio.to_thread(load_vector, init)).cpu()
        else:
            model = self.trainer.init_model(self.seed).cpu()  # deterministic: any leader gets the same
        base_hash, _ = await asyncio.to_thread(self.blobs.put, vector_to_bytes(model), "model")
        return model, base_hash

    async def _resume(self, r: RoundState, model, base_hash):
        """Take over a round the previous leader left open (section 6, failover table)."""
        self._event("resume_round", round_id=r.round_id, phase=r.phase.value, accepted=len(r.accepted))
        log.info("resuming round %d in phase %s with %d accepted", r.round_id, r.phase, len(r.accepted))
        self.track = RoundTrack(r.round_id, time.monotonic())
        row = {"round_id": r.round_id, "cohort": len(r.cohort), "resumed": r.phase.value,
               "leader": self.node_id, "term": self.rlog.term}
        if r.phase == Phase.COLLECTING:
            if len(r.accepted) == len(self._expected_inputs(r)) or \
                    (self.async_mode and len(r.accepted) >= self.buffer):
                self.track.all_in.set()
            self._send_round_start(r)  # tell rejoined clients about it
            return await self._close_round(r, model, base_hash, T=0.0, allow_extension=False)
        if r.phase == Phase.SURVIVORS:  # S and D are fixed: unmask exactly those sets
            return await self._finish_secagg(r, model, base_hash, row)
        if r.phase == Phase.AGGREGATED:
            return await self._resume_aggregated(r, model, base_hash, row)
        # KEYS: the shares the old leader relayed are gone with it. Nothing has been unmasked,
        # so aborting is safe; the round reopens under a new id.
        return await self._abort_round(r, f"takeover in {r.phase}", row, model, base_hash)

    # ================================================================== rounds
    def _round_start_for(self, r: RoundState, cid: str) -> pb.CoordinatorEvent:
        rs = pb.RoundStart(fence=self._fence(r.round_id), model_hash=r.base_model_hash, cohort=r.cohort,
                           deadline_unix_ms=r.deadline_unix_ms, config_hash=self.cfg_hash, secagg=r.secagg)
        if r.secagg:
            gid = r.group_of(cid)
            if gid is not None:
                params = self._sa_params(r, gid)
                neighbours_for = getattr(secagg_leader, "neighbours_for", None)  # SecAgg+ (WP5)
                if neighbours_for is not None:
                    del params.neighbours[:]
                    params.neighbours.extend(neighbours_for(self, r, gid, cid) or [])
                rs.secagg_params.CopyFrom(params)
        return pb.CoordinatorEvent(round_start=rs)

    def _send_round_start(self, r: RoundState) -> None:
        for cid in r.cohort:
            self._send([cid], self._round_start_for(r, cid))

    async def _wait_until(self, deadline_unix_ms: int, event: asyncio.Event) -> None:
        timeout = max(0.0, deadline_unix_ms / 1000 - time.time())
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(event.wait(), timeout)

    async def _one_round(self, model, base_hash):
        cfg = self.cfg
        await self._await_rejoin()
        r_id = self.sm.next_round_id
        now = time.monotonic()
        dead_after = float(self.dcfg["dead_after_s"])
        infos = [ClientInfo(c.client_id, c.n_samples, alive=now - c.last_seen < dead_after)
                 for c in self.clients.values()]
        if self.async_mode:  # every live client trains continuously; the round is a buffer
            cohort = sorted(i.client_id for i in infos if i.alive)
            T = float(cfg["async"]["max_wait_s"])
        else:
            size = cohort_size(cfg["round"], sum(i.alive for i in infos))
            cohort = self.selector.select(infos, size, rng(self.seed, "select", r_id))
            T = self.policy.deadline()
        secagg = bool(cfg["secagg"]["enabled"])
        groups = secagg_groups_for(cfg, cohort, self.seed, r_id) if secagg else []
        await self._failpoint(r_id, "before_open")
        self.track = RoundTrack(r_id, time.monotonic())
        opened_ms = int(time.time() * 1000)
        await self._propose(open=pb.OpenRound(
            round_id=r_id, base_model_hash=base_hash, cohort=cohort,
            deadline_unix_ms=opened_ms + int(T * 1000), config_hash=self.cfg_hash, secagg=secagg,
            groups=groups, opened_unix_ms=opened_ms))
        r = self.sm.rounds[r_id]
        await self._failpoint(r_id, "after_open")
        if secagg:
            self._sa_reset(r_id)
        self._send_round_start(r)
        if secagg and not await self._secagg_keys(r):
            row = {"round_id": r_id, "cohort": len(cohort), "leader": self.node_id, "term": self.rlog.term}
            return await self._abort_round(r, "no SecAgg group reached its threshold", row, model, base_hash)
        return await self._close_round(r, model, base_hash, T=T, allow_extension=True)

    async def _abort_round(self, r: RoundState, reason: str, row: dict, model, base_hash):
        await self._propose(aborted=pb.Aborted(round_id=r.round_id, reason=reason))
        self._send(r.cohort, pb.CoordinatorEvent(round_aborted=pb.RoundAborted(
            fence=self._fence(r.round_id), reason=reason)))
        row.update(outcome="abort", abort_reason=reason, accepted=len(r.accepted))
        self._log_row(row, self.track)
        return model, base_hash

    async def _plain_inputs(self, accepted, r: RoundState | None = None) -> list[WeightedInput]:
        """The accepted updates in sorted order. Async: each scaled by its staleness discount
        s(tau), tau from the logged base round, exactly as emulated FedBuff scales the vector
        (not the weight, which a weighted mean would divide back out)."""
        discount = None
        if self.async_mode and r is not None:
            from dfl.workloads import staleness_scale as discount  # = fedbuff.staleness_discount
        exponent = float(self.cfg["async"]["staleness_exponent"])
        inputs = []
        for cid in sorted(accepted):
            a = accepted[cid]
            vec = bytes_to_vector(await asyncio.to_thread(self.blobs.get, a.update_hash))
            if discount is not None:
                tau = r.staleness(a.base_round, self.sm.rounds)
                if tau:
                    vec = vec * discount(tau, exponent)
            inputs.append(WeightedInput(cid, vec, a.weight))
        return inputs

    async def _finish_secagg(self, r: RoundState, model, base_hash, row, accepted: dict | None = None):
        """Survivor sets are committed (or get committed now); unmask and aggregate."""
        if r.phase == Phase.COLLECTING:
            await self._secagg_survivors(r)
        if r.phase != Phase.SURVIVORS:
            reason = f"survivor sets not committed ({r.phase})"
            return await self._abort_round(r, reason, row, model, base_hash)
        contributing = sum(len(g["survivors"]) for g in r.groups.values()
                           if len(g["survivors"]) >= g["threshold"])
        if contributing < self.k:
            return await self._abort_round(r, f"{contributing} survivors in viable groups < K={self.k}",
                                           row, model, base_hash)
        inputs = await self._secagg_unmask(r)
        unmasked = sum(len(r.groups[int(i.source_id[1:])]["survivors"]) for i in inputs)
        if unmasked < self.k:
            return await self._abort_round(r, f"only {unmasked} inputs unmasked < K={self.k}",
                                           row, model, base_hash)
        row["contributing"] = unmasked
        snapshot = dict(r.accepted) if accepted is None else accepted  # survivors fixed: no more accepts
        return await self._aggregate_and_commit(r, inputs, snapshot, model, base_hash, row)

    async def _close_round(self, r: RoundState, model, base_hash, T: float, allow_extension: bool):
        track = self.track
        await self._wait_until(r.deadline_unix_ms, track.all_in)
        extended = False
        if allow_extension and len(r.accepted) < self.k:
            extended = True
            ext = float(self.cfg["round"]["deadline"]["extension_frac"])
            await self._propose(extend=pb.DeadlineExtended(
                round_id=r.round_id, deadline_unix_ms=r.deadline_unix_ms + int(T * ext * 1000)))
            await self._wait_until(r.deadline_unix_ms, track.all_in)

        async with self.submit_lock:  # nothing is accepted after this point (B4)
            track.closed = True
            accepted = dict(r.accepted)
            phase_ok = r.phase == Phase.COLLECTING
        await self._failpoint(r.round_id, "after_deadline")
        self.policy.observe(round_arrivals(r))  # from the log, exactly as rebuild() replays it (B6)
        row = {"round_id": r.round_id, "cohort": len(r.cohort), "accepted": len(accepted),
               "late": len(track.late),  # REJECTED_LATE received during this round's window
               "missing": len(r.cohort) - len(accepted),
               "deadline_s": T, "extended": extended, "round_time_s": time.monotonic() - track.opened_at,
               "leader": self.node_id, "term": self.rlog.term}

        if not phase_ok:
            return await self._abort_round(r, f"collection ended in phase {r.phase}", row, model, base_hash)
        if r.secagg:
            return await self._finish_secagg(r, model, base_hash, row, accepted)
        if len(accepted) < self.k:
            return await self._abort_round(r, f"{len(accepted)} < K={self.k}", row, model, base_hash)
        row["contributing"] = len(accepted)
        if self.async_mode:
            taus = [r.staleness(a.base_round, self.sm.rounds) for a in accepted.values()]
            row.update(staleness_mean=sum(taus) / len(taus), staleness_max=max(taus))
        return await self._aggregate_and_commit(r, await self._plain_inputs(accepted, r), accepted, model,
                                                base_hash, row)

    def _aggregate(self, r: RoundState, inputs: list[WeightedInput], model):
        """Deterministic: inputs in sorted order, fixed-point sum."""
        ctx = RoundContext(r.round_id, self.seed, model, self.cfg, min_participants=self.k)
        return self.aggregator.aggregate(inputs, ctx)

    async def _aggregate_and_commit(self, r: RoundState, inputs: list[WeightedInput],
                                    accepted: dict[str, Accepted], model, base_hash, row):
        """Aggregate the snapshot taken when collection closed, log it, commit (B4)."""
        if accepted != r.accepted:  # cannot happen while track.closed holds; never aggregate a moving set
            return await self._abort_round(r, "accepted set changed after collection closed", row,
                                           model, base_hash)
        try:
            agg = self._aggregate(r, inputs, model)
        except (OverflowError, ValueError) as e:  # e.g. a NaN/inf or oversized update: abort, don't crash-loop
            self._event("aggregate_failed", round_id=r.round_id, error=str(e))
            return await self._abort_round(r, f"aggregation failed: {e}", row, model, base_hash)
        result_hash, _ = await asyncio.to_thread(self.blobs.put, vector_to_bytes(agg), "aggregate")
        await self._propose(aggregated=pb.Aggregated(round_id=r.round_id, result_hash=result_hash,
                                                     accepted_set_hash=accepted_set_hash(r.round_id, accepted)))
        await self._failpoint(r.round_id, "after_aggregated")
        return await self._commit_aggregate(r, agg, result_hash, accepted, model, row)

    async def _resume_aggregated(self, r: RoundState, model, base_hash, row):
        """B5: the aggregate blob named in the log is authoritative: new = base + lr * logged.
        A recompute only verifies it (plain) and a mismatch is reported, not fatal; SecAgg
        does not unmask again. Only if the blob is gone is the round rebuilt from its inputs,
        and if that does not reproduce the logged hash the round aborts."""
        accepted = dict(r.accepted)
        logged = None
        with contextlib.suppress(BlobUnavailable):
            logged = bytes_to_vector(await asyncio.to_thread(self.blobs.get, r.result_hash))
        if logged is not None and r.secagg:
            return await self._commit_aggregate(r, logged, r.result_hash, accepted, model, row)
        again = again_hash = None
        try:
            inputs = await self._secagg_unmask(r) if r.secagg else await self._plain_inputs(accepted, r)
            again = self._aggregate(r, inputs, model)
            again_hash = hashlib.sha256(vector_to_bytes(again)).hexdigest()
        except BlobUnavailable as e:
            self._event("recompute_skipped", round_id=r.round_id, error=str(e))
        same = again_hash == r.result_hash
        self._event("recomputed_aggregate", round_id=r.round_id, matches_logged=same)
        if not same:
            self._event("recompute_mismatch", round_id=r.round_id, logged=r.result_hash,
                        recomputed=again_hash, logged_blob=logged is not None)
        if logged is not None:
            return await self._commit_aggregate(r, logged, r.result_hash, accepted, model, row)
        if same:
            await asyncio.to_thread(self.blobs.put, vector_to_bytes(again), "aggregate")  # restore the blob
            return await self._commit_aggregate(r, again, r.result_hash, accepted, model, row)
        return await self._abort_round(r, "logged aggregate blob missing and recompute differs", row,
                                       model, base_hash)

    async def _commit_aggregate(self, r: RoundState, agg, result_hash: str, accepted: dict[str, Accepted],
                                model, row):
        new_model = model + float(self.cfg["aggregation"]["server_lr"]) * agg
        model_hash, _ = await asyncio.to_thread(self.blobs.put, vector_to_bytes(new_model), "model")
        await self._propose(committed=pb.Committed(round_id=r.round_id, model_hash=model_hash,
                                                   accepted_count=len(accepted)))
        self._event("round_committed", round_id=r.round_id)  # E5 recovery time is measured to this
        await self._failpoint(r.round_id, "after_committed")
        track = self.track
        self._send(r.cohort, pb.CoordinatorEvent(round_committed=pb.RoundCommitted(
            fence=self._fence(r.round_id), model_hash=model_hash, accepted_count=len(accepted),
            bytes_in=track.bytes_up if track else 0, bytes_out=track.bytes_down if track else 0)))

        row.update(outcome="commit", committed_round=self.sm.committed_rounds, accepted=len(accepted),
                   model_sha256=tensor_hash(new_model), model_blob=model_hash, result_blob=result_hash)
        every = int(self.cfg["eval"]["every"])
        if self.sm.committed_rounds % every == 0 or self.sm.committed_rounds == self.target:
            m = await asyncio.to_thread(self.trainer.evaluate, new_model, self.x_test, self.y_test)
            row.update(test_loss=m["loss"], test_acc=m["accuracy"])
            if self.asr_set is not None:  # backdoor success: triggered test images sent to the target
                a = await asyncio.to_thread(self.trainer.evaluate, new_model, *self.asr_set)
                row["asr"] = a["accuracy"]
        self._log_row(row, track)
        return new_model, model_hash

    def _log_row(self, row: dict, track: RoundTrack | None) -> None:
        row.update(bytes_down=track.bytes_down if track else 0, bytes_up=track.bytes_up if track else 0,
                   ctrl_bytes=track.ctrl_bytes if track else 0)
        self.cum_bytes += row["bytes_down"] + row["bytes_up"]
        row.update(cum_bytes=self.cum_bytes, wall_clock_s=time.monotonic() - self.t_start)
        self.run.log(row)
        log.info("round %d %s accepted=%d/%d late=%d acc=%s", row["round_id"], row["outcome"],
                 row["accepted"], row.get("cohort", 0), row.get("late", 0), row.get("test_acc", "-"))

    async def _finish(self) -> None:
        done = pb.CoordinatorEvent(finished=pb.TrainingFinished(
            fence=self._fence(self.sm.next_round_id), model_hash=self.sm.model_hash,
            committed_rounds=self.sm.committed_rounds))
        self._send(list(self.clients), done)
        model = bytes_to_vector(await asyncio.to_thread(self.blobs.get, self.sm.model_hash))
        final = self.trainer.evaluate(model, self.x_test, self.y_test)
        self.run.meta.update(mode="deployment", split_sha256=self.split_digest,
                             n_params=int(model.numel()))
        self.run.finish(final_test_acc=final["accuracy"], final_test_loss=final["loss"],
                        final_model_sha256=tensor_hash(model), final_model_blob=self.sm.model_hash,
                        committed=self.sm.committed_rounds, rounds_opened=self.sm.next_round_id,
                        term=self.rlog.term, finishing_leader=self.node_id,
                        rejected_log_entries=len(self.sm.rejected), submissions=self.submit_counts)
        self._event("finished", committed=self.sm.committed_rounds)


async def serve(cfg: dict, node_id: str | None, run_dir: Path | None) -> None:
    dc = cfg["deploy"]
    replicas = dc.get("replicas") or []
    state_root = Path(dc["state_dir"])
    run = Run(cfg, run_dir=run_dir)
    emit.configure(run.dir / "obs", node=node_id or "coord-1", push=(cfg.get("obs") or {}).get("push"))
    if replicas:
        from dfl.raft.core import RaftConfig
        from dfl.raft.node import RaftLog

        me = next(r for r in replicas if r["id"] == node_id)
        rc = dc["raft"]
        rlog: ReplicatedLog = RaftLog(
            node_id, {r["id"]: r["raft"] for r in replicas}, {r["id"]: r["client"] for r in replicas},
            state_root / node_id / "raft",
            RaftConfig(election_timeout_ms=tuple(rc["election_timeout_ms"]),
                       heartbeat_ms=int(rc["heartbeat_ms"])),
            rpc_timeout_s=float(rc["rpc_timeout_s"]))
        await rlog.start(int(me["raft"].rsplit(":", 1)[1]))
        port = int(me["client"].rsplit(":", 1)[1])
    else:
        node_id = node_id or "coord-1"
        rlog = LocalLog(state_root / "coordinator", node_id)
        port = int(dc["coordinator"].rsplit(":", 1)[1])

    coord = Coordinator(cfg, rlog, run, node_id)
    server = grpc.aio.server(options=GRPC_OPTIONS)
    rpc.add_CoordinatorServicer_to_server(coord, server)
    server.add_insecure_port(f"0.0.0.0:{port}")
    await server.start()
    log.info("coordinator %s on :%d term=%d run=%s", node_id, port, rlog.term, run.run_id)
    stats = asyncio.create_task(_obs_stats_loop())
    try:
        await coord.lead()
        await asyncio.sleep(1.5)  # let Finished events drain and followers catch up
    finally:
        stats.cancel()
        emit.emit("obs", **emit.stats())  # final {sent, dropped}, so the collector can detect drops
        await server.stop(grace=1.0)
        if hasattr(rlog, "stop"):
            await rlog.stop()
    if coord.rlog.is_leader or not replicas:
        print(f"run {run.run_id}: final acc {run.meta.get('final_test_acc', float('nan')):.4f}  -> {run.dir}",
              flush=True)


async def _obs_stats_loop(every_s: float = 5.0) -> None:
    while True:
        await asyncio.sleep(every_s)
        emit.emit("obs", **emit.stats())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--node-id", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = load_config(a.config, a.overrides)  # must hash identically on every process
    asyncio.run(serve(cfg, a.node_id, Path(a.run_dir) if a.run_dir else None))


if __name__ == "__main__":
    main(sys.argv[1:])
