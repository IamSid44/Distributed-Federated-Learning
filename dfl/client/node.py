"""A federated client process.

    python -m dfl.client.node --config experiments/e1/iid.yaml --index 0 [key=value ...]

Loads only its own shard file, joins the leader, and for every RoundStart that
names it: fetch the model by hash (verified), train, upload the delta to the
blob store, SubmitUpdate with the fence token. Resubmission after a timeout is
safe: the leader answers DUPLICATE.

Fencing (B2): the client remembers the newest fence it has seen for every round (`fences`), even
while it is busy training that round, and always submits under it. A new leader re-announces an
open round with a RoundStart in its own term; an update rejected as REJECTED_STALE_TERM is resent
at once if a newer fence is already known, otherwise it waits in `unacked` for that RoundStart.
Every resubmission of a round carries the same update blob, so the leader can only answer
ACCEPTED or DUPLICATE, never count it twice or see two different updates. RoundAborted drops all
state of that round (B7): training stops at the next step, nothing is (re)submitted, and its
SecAgg secrets are forgotten.

Async FedBuff (`async.enabled`): the client trains back to back on the newest model it has seen
and offers the update, tagged with the round it trained from (`base_round`), to the newest open
round; the leader applies the staleness discount. REJECTED_LATE ("buffer full"), NOT_IN_COHORT or
an aborted round only move the same update on to the next round. After an update is placed in
round R the client waits for a round newer than R before training again (a second update for R
would only be a conflict).

Byzantine clients (`attack.*`, dfl.plugins.attacks.malicious_indices picks the same seeded set as
the emulator, or `attack.clients`): from `attack.start_round` on, the shard is poisoned before
training and the delta corrupted after it, then submitted (plain or masked) like any other.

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
import inspect
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import grpc
import numpy as np
import torch

from dfl.blobstore.pool import BlobPool
from dfl.common.cpus import client_threads
from dfl.common.seeds import rng, set_global_determinism
from dfl.common.serialize import bytes_to_vector, vector_to_bytes
from dfl.config import config_hash, load_config
from dfl.data.split import client_id
from dfl.interfaces import RoundContext
from dfl.net.routes import resolve
from dfl.obs import emit
from dfl.plugins.attacks import NEEDS_BENIGN_STATS, build_attack, malicious_indices
from dfl.proto import fl_pb2 as pb
from dfl.proto import fl_pb2_grpc as rpc
from dfl.secagg.protocol import RevealRefused, RevealStore, SecAggAbort, SecAggClient, quantize
from dfl.workloads import expected_weight

log = logging.getLogger("dfl.client")
RETRYABLE = {grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED}
# SecAgg+ neighbour lists are passed only if this SecAggClient knows about them (WP5 adds the kwarg).
try:
    _SA_NEIGHBOURS = "neighbours" in inspect.signature(SecAggClient).parameters
except (TypeError, ValueError):
    _SA_NEIGHBOURS = False
MAX_REFENCE = 8  # immediate resubmissions under ever newer fences within one _submit call


def _fsync_dir(path: Path) -> None:
    """Make a rename in `path` durable. Not possible on Windows (directories cannot be opened)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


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
        torch.set_num_threads(client_threads(n))  # within this job's CPUs, not the whole machine

        dev = self.dcfg["client_device"]
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        from dfl.workloads import client_workload  # its fedlora imports are lazy: vision needs none

        # this client's data only; device: where received models live (fedlora: cpu)
        self.trainer, self.shard, self.device = client_workload(cfg, index, dev)
        self._setup_attack(cfg, index)
        self.async_mode = bool(cfg["async"]["enabled"])

        sim = cfg["sim"]
        self.slowdown = float({int(k): v for k, v in (sim.get("slowdown") or {}).items()}.get(index, 1.0))
        self.crash_round = {int(k): int(v) for k, v in (sim.get("crash") or {}).items()}.get(index)
        drops = sim.get("sa_drop_after_share") or {}
        self.sa_drop_round = {int(k): int(v) for k, v in drops.items()}.get(index)
        self.dropout_prob = float(sim.get("dropout_prob", 0.0))

        self.blobs = BlobPool([resolve(a) for a in self.dcfg["blobs"]])
        self.state_path = state_dir / f"{self.cid}.json"
        self.events_path = state_dir / f"{self.cid}.jsonl"
        state_dir.mkdir(parents=True, exist_ok=True)
        st = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.highest_term = int(st.get("highest_term", 0))
        self.abandon_stale = bool(self.dcfg.get("abandon_stale", False))
        self._init_round_state()
        self.reveals = RevealStore(state_dir / f"{self.cid}.reveals.json")

    def _setup_attack(self, cfg: dict, index: int) -> None:
        """Byzantine client: the same seeded malicious set as the emulator (or attack.clients)."""
        ac = cfg["attack"]
        n = int(cfg["clients"]["n"])
        bad = malicious_indices(ac, n, self.seed)
        self.attack = None
        self.attack_start = int(ac.get("start_round", 0))
        if index not in bad:
            return
        if ac["name"] in NEEDS_BENIGN_STATS:
            raise ValueError(f"attack {ac['name']!r} needs the honest updates' statistics; emulation only")
        nc = getattr(self.trainer, "num_classes", None)
        if nc is None:
            nc = int(self.shard.y.max()) + 1 if self.shard.y.dtype == torch.long else 10
        self.attack = build_attack(ac, n, len(bad), int(nc))

    def _init_round_state(self) -> None:
        self.busy: set[int] = set()
        # One round at a time: the trainer owns a single model object.
        self.round_lock = asyncio.Lock()
        self.newest_round = -1          # highest round id announced by the leader
        # round_id -> newest fence seen for it (RoundStart, KeyRoster, ShareBundle). Updated even
        # while that round is being trained, so the submission goes out under the newest term.
        self.fences: dict[int, pb.Fence] = {}
        # round_id -> submission with no definite answer yet (lost reply, NOT_LEADER, failover)
        self.unacked: dict[int, pb.SubmitUpdateRequest] = {}
        self.inflight: set[int] = set()        # rounds with a SubmitUpdate call outstanding
        self.submitted: dict[int, str] = {}    # round_id -> the one update hash ever sent for it
        self.aborted: set[int] = set()         # rounds the leader aborted: drop all their work
        # Secure aggregation: per-round protocol state, and the persistent reveal record (C7).
        self.sa: dict[int, SecAggClient] = {}
        self.sa_meta: dict[int, tuple[int, int]] = {}
        self.sa_trained: dict[int, asyncio.Future] = {}
        # Async (FedBuff): the newest RoundStart, a wake-up for the training loop, and the loop.
        self._latest_rs: pb.RoundStart | None = None
        self._new_round = asyncio.Event()
        self._async_task: asyncio.Task | None = None

    # ------------------------------------------------------------------ persistence
    def _see_term(self, term: int) -> bool:
        """Fencing: refuse anything from a lower term than we have seen. Persisted."""
        if term < self.highest_term:
            return False
        if term > self.highest_term:
            self.highest_term = term
            tmp = self.state_path.with_suffix(".tmp")
            with tmp.open("w") as f:  # durable before it is acted on (B7): fsync file, rename, dir
                f.write(json.dumps({"highest_term": term}))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.state_path)
            _fsync_dir(self.state_path.parent)
        return True

    def _event(self, **row) -> None:
        row.update(t=time.time(), client_id=self.cid)
        with self.events_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        emit.emit("client", **row)

    # ------------------------------------------------------------------ fences
    def _note_fence(self, fence: pb.Fence) -> None:
        cur = self.fences.get(fence.round_id)
        if cur is None or fence.term > cur.term:
            f = pb.Fence()
            f.CopyFrom(fence)
            self.fences[fence.round_id] = f

    def _newest_fence(self, fence: pb.Fence) -> pb.Fence:
        """`fence`, or a newer one known for the same round."""
        cur = self.fences.get(fence.round_id)
        return cur if cur is not None and cur.term > fence.term else fence

    def _has_newer_fence(self, req: pb.SubmitUpdateRequest) -> bool:
        return self._newest_fence(req.fence).term > req.fence.term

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
        return [resolve(r["client"]) for r in replicas] or [resolve(self.dcfg["coordinator"])]

    async def _find_leader(self, deadline: float) -> tuple[grpc.aio.Channel, pb.JoinReply]:
        """Try every coordinator, following NOT_LEADER hints, until one accepts the join.

        F4: Join carries no term and Subscribe/Heartbeat only the highest *term* seen, not a full
        fence (term, round_id). That is enough here: a stale leader is refused by term alone, and
        per-round fences only arrive with round events, which `_dispatch` checks; round-level
        staleness is caught by the leader's fence check on SubmitUpdate."""
        addrs = self._coordinator_addrs()
        i = 0
        hint = ""
        while True:
            addr = resolve(hint) if hint else addrs[i % len(addrs)]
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
            self._resubmit_refenced()
            finished = False
            self.leader_suspect = False
            stream = self.stub.Subscribe(pb.SubscribeRequest(client_id=self.cid,
                                                             highest_term_seen=self.highest_term))
            hb = asyncio.create_task(self._heartbeats(stream))
            try:
                async for ev in stream:
                    if await self._dispatch(ev):
                        finished = True
                        break
            except grpc.aio.AioRpcError as e:
                log.warning("%s: stream to coordinator lost (%s); finding the leader", self.cid,
                            e.code().name)
            except asyncio.CancelledError:
                if not self.leader_suspect:  # a real cancellation of this task, not our detector
                    raise
            finally:
                hb.cancel()
                await ch.close()
            if finished:
                return
            await asyncio.sleep(0.2)

    def _resubmit_refenced(self) -> None:
        """After a reconnect: resend submissions whose fate we never learned, but only those for
        which a newer fence is already known. The rest wait for the new leader's RoundStart
        (sent on Subscribe while the round is open); resending them under the old fence would
        only earn REJECTED_STALE_TERM."""
        for r, req in list(self.unacked.items()):
            if r not in self.inflight and self._has_newer_fence(req):
                asyncio.create_task(self._submit(req, resubmit=True))

    async def _heartbeats(self, stream=None) -> None:
        """Heartbeats double as the client's leader failure detector. A leader cut off by a silent
        partition never breaks the Subscribe stream, so without this a client keeps retrying its
        update against a node that can no longer commit anything, and the new leader's round runs
        out of time without it. After `deploy.leader_misses` consecutive heartbeats that fail or
        are answered NOT_LEADER, the stream is cancelled and run() finds the leader again."""
        period = float(self.dcfg["heartbeat_s"])
        timeout = max(period, float(self.dcfg["rpc_timeout_s"]))  # a slow link is not a dead leader
        limit = int(self.dcfg.get("leader_misses", 2))
        misses = 0
        while True:
            try:
                reply = await self.stub.Heartbeat(pb.HeartbeatRequest(client_id=self.cid,
                                                                      highest_term_seen=self.highest_term),
                                                  timeout=timeout)
                misses = 0 if reply.ack.status == pb.ACCEPTED else misses + 1
            except grpc.aio.AioRpcError:
                misses += 1
            if limit > 0 and misses >= limit and stream is not None:
                self.leader_suspect = True
                self._event(kind="leader_suspect", misses=misses)
                log.warning("%s: %d heartbeats unanswered or refused; finding the leader", self.cid, misses)
                stream.cancel()
                return
            await asyncio.sleep(period)

    async def _dispatch(self, ev: pb.CoordinatorEvent) -> bool:
        kind = ev.WhichOneof("event")
        msg = getattr(ev, kind)
        if not self._see_term(msg.fence.term):
            self._event(kind=kind, round_id=msg.fence.round_id, status="ignored_stale_term")
            return False
        if kind in ("round_start", "key_roster", "share_bundle"):
            self._note_fence(msg.fence)
        if kind == "round_start":
            self.newest_round = max(self.newest_round, msg.fence.round_id)
            r = msg.fence.round_id
            if r in self.aborted:
                pass
            elif getattr(self, "async_mode", False):
                if r in self.unacked and r not in self.inflight:  # a new leader re-announced it
                    asyncio.create_task(self._submit(self.unacked[r], resubmit=True))
                self._async_notify(msg)
            elif self.cid in msg.cohort and r not in self.busy:
                self.busy.add(r)
                asyncio.create_task(self._do_round(msg))
            elif r in self.unacked and r not in self.inflight:
                # A (new) leader re-announced a round we already submitted for: resubmit the same
                # update under the newest fence. The leader answers ACCEPTED or DUPLICATE, never
                # counts it twice. A call still in flight re-fences itself if it fails.
                asyncio.create_task(self._submit(self.unacked[r], resubmit=True))
            # else: still training r (it submits under the fence just noted), or already done.
        elif kind == "round_aborted":
            self._round_aborted(msg)
        elif kind == "key_roster":
            asyncio.create_task(self._sa_share_keys(msg))
        elif kind == "share_bundle":
            asyncio.create_task(self._sa_submit(msg))
        elif kind == "unmask_request":
            asyncio.create_task(self._sa_unmask(msg))
        elif kind == "finished":
            log.info("%s: training finished after %d rounds", self.cid, msg.committed_rounds)
            return True
        return False

    def _round_aborted(self, msg: pb.RoundAborted) -> None:
        """The leader aborted round r (it reopens under a new id): drop everything of r. Training
        in progress stops at its next step (should_stop), queued work skips r, the SecAgg
        secrets of r are forgotten, and its update is never (re)submitted."""
        r = msg.fence.round_id
        self.aborted.add(r)
        had_unacked = self.unacked.pop(r, None) is not None
        fut = self.sa_trained.pop(r, None)
        if fut is not None and not fut.done():
            fut.cancel()
        self.sa.pop(r, None)
        self.sa_meta.pop(r, None)
        self.fences.pop(r, None)
        self._event(kind="round_aborted", round_id=r, term=msg.fence.term, reason=msg.reason,
                    busy=r in self.busy, dropped_unacked=had_unacked)
        log.info("%s: round %d aborted by the leader (%s)", self.cid, r, msg.reason)

    async def _do_round(self, rs: pb.RoundStart) -> None:
        r = rs.fence.round_id
        if r in self.aborted:
            return
        if self.crash_round is not None and r >= self.crash_round:
            log.warning("%s: crashing at round %d", self.cid, r)
            self._event(kind="crash", round_id=r)
            os._exit(137)  # abrupt, like SIGKILL: no cleanup, no goodbye
        if rng(self.seed, "dropout", r, self.cid).random() < self.dropout_prob:
            self._event(kind="round", round_id=r, status="dropped_out")
            return
        if rs.secagg:
            await self._sa_begin(rs)  # advertise keys right away; training runs meanwhile
        async with self.round_lock:
            if r in self.aborted:
                self._event(kind="round", round_id=r, status="skipped_aborted")
                return
            if r < self.newest_round:
                # A newer round was announced while this one waited behind a slow one: it is
                # certainly late, so do not even start. (The round in flight still finishes and
                # submits, and the leader rejects it as late; that is the behaviour E4 measures.)
                self._event(kind="round", round_id=r, status="skipped_superseded")
                if r in self.sa_trained:
                    self.sa_trained[r].cancel()
                return
            try:
                await self._train_and_submit(rs)
            except Exception as e:  # e.g. CUDA OOM, blob store down: record it, keep serving rounds
                log.exception("%s round %d failed", self.cid, r)
                self._event(kind="round", round_id=r, status=f"failed:{type(e).__name__}", error=str(e)[:200])
                fut = self.sa_trained.get(r)
                if fut is not None and not fut.done():
                    fut.cancel()

    async def _train_and_submit(self, rs: pb.RoundStart) -> None:
        r = rs.fence.round_id
        t0 = time.monotonic()
        model_bytes = await asyncio.to_thread(self.blobs.get, rs.model_hash)  # verified by hash
        model = bytes_to_vector(model_bytes, self.device)
        ctx = RoundContext(r, self.seed, model, self.cfg, client_id=self.cid, n_samples=len(self.shard),
                           min_participants=int(self.cfg["round"]["min_participants"]))
        ctx.extra["should_stop"] = lambda: r in self.aborted or (self.abandon_stale and self.newest_round > r)
        t_train = time.monotonic()
        delta, n_k, loss = await self._local_train(model, r, ctx)
        train_s = time.monotonic() - t_train
        if self.slowdown > 1.0:  # a slower device takes proportionally longer
            await asyncio.sleep((self.slowdown - 1.0) * train_s)
        if r in self.aborted:
            self._event(kind="round", round_id=r, status="abandoned_aborted", train_s=train_s)
            return
        if self.abandon_stale and self.newest_round > r:
            self._event(kind="round", round_id=r, status="abandoned_stale", train_s=train_s)
            if r in self.sa_trained:
                self.sa_trained[r].cancel()
            return
        if rs.secagg:  # the masked upload happens once the ShareBundle arrives
            fut = self.sa_trained.get(r)
            if fut is not None and not fut.done():
                fut.set_result((delta.cpu(), n_k, loss, train_s, len(model_bytes), t0))
            return

        weight = expected_weight(self.cfg, n_k, False)
        data = vector_to_bytes(delta.cpu())
        update_hash, replicas = await asyncio.to_thread(self.blobs.put, data, "update")
        req = pb.SubmitUpdateRequest(fence=self._newest_fence(rs.fence), client_id=self.cid,
                                     update_hash=update_hash, n_samples=n_k, weight=weight,
                                     bytes_down=len(model_bytes),
                                     bytes_up=len(data))
        status = await self._submit(req)
        self._event(kind="round", round_id=r, status=status, update_hash=update_hash, n=n_k,
                    loss=loss, train_s=train_s, total_s=time.monotonic() - t0, replicas=replicas,
                    bytes_down=len(model_bytes), bytes_up=len(data), malicious=self._attacking(r))
        wait = getattr(self.trainer, "lock_wait_s", 0.0)  # FedLoRA: time queued for the shared GPU
        log.info("%s round %d: %s (train %.1fs incl. %.1fs GPU wait, loss %.4f)", self.cid, r, status,
                 train_s, wait, loss)

    def _attacking(self, r: int) -> bool:
        return getattr(self, "attack", None) is not None and r >= self.attack_start

    async def _local_train(self, model, r: int, ctx: RoundContext):
        """Train on the shard; a Byzantine client poisons the shard first and corrupts the delta
        after (from attack.start_round on), before any masking or upload."""
        attacking = self._attacking(r)
        shard = self.attack.poison_shard(self.shard, ctx) if attacking else self.shard
        delta, n_k, loss = await asyncio.to_thread(self.trainer.train, model, shard, ctx)
        if attacking:
            delta = self.attack.corrupt(delta, shard, ctx)
        return delta, n_k, loss

    # ------------------------------------------------------------------ async FedBuff
    def _async_notify(self, rs: pb.RoundStart) -> None:
        if self._latest_rs is None or rs.fence.round_id >= self._latest_rs.fence.round_id:
            self._latest_rs = rs
        self._new_round.set()
        if self._async_task is None or self._async_task.done():
            self._async_task = asyncio.create_task(self._async_loop())

    async def _wait_round_after(self, r: int) -> pb.RoundStart:
        """The newest RoundStart once one newer than round r (and not aborted) has arrived."""
        while True:
            rs = self._latest_rs
            if rs is not None and rs.fence.round_id > r and rs.fence.round_id not in self.aborted:
                return rs
            self._new_round.clear()
            await self._new_round.wait()

    async def _async_loop(self) -> None:
        """FedBuff client: train on the newest model, offer the update to the newest open round,
        then train again once a round newer than the one it landed in has opened. Never dies
        silently: a failed step is recorded and the loop carries on with the next round."""
        placed = -1  # newest round this client's update went to (or was skipped for)
        while True:
            rs = await self._wait_round_after(placed)
            try:
                placed = await self._async_step(rs)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # e.g. blob store down: record it, keep going
                log.exception("%s async step from round %d failed", self.cid, rs.fence.round_id)
                self._event(kind="round", round_id=rs.fence.round_id, status=f"failed:{type(e).__name__}",
                            error=str(e)[:200])
                placed = rs.fence.round_id
                await asyncio.sleep(0.5)

    async def _async_step(self, rs: pb.RoundStart) -> int:
        """Train once from round b = rs's model and place the update; returns the round it went to."""
        b = rs.fence.round_id
        if self.crash_round is not None and b >= self.crash_round:
            log.warning("%s: crashing at round %d", self.cid, b)
            self._event(kind="crash", round_id=b)
            os._exit(137)
        if rng(self.seed, "dropout", b, self.cid).random() < self.dropout_prob:
            self._event(kind="round", round_id=b, status="dropped_out")
            return b
        t0 = time.monotonic()
        model_bytes = await asyncio.to_thread(self.blobs.get, rs.model_hash)
        model = bytes_to_vector(model_bytes, self.device)
        ctx = RoundContext(b, self.seed, model, self.cfg, client_id=self.cid, n_samples=len(self.shard),
                           min_participants=int(self.cfg["round"]["min_participants"]))
        t_train = time.monotonic()
        delta, n_k, loss = await self._local_train(model, b, ctx)
        train_s = time.monotonic() - t_train
        if self.slowdown > 1.0:
            await asyncio.sleep((self.slowdown - 1.0) * train_s)
        # Unscaled: the leader applies s(tau) from base_round, so the discount cannot be skipped.
        data = vector_to_bytes(delta.cpu())
        update_hash, replicas = await asyncio.to_thread(self.blobs.put, data, "update")
        weight = expected_weight(self.cfg, n_k, False)
        cur = self._latest_rs
        status = "not_sent"
        while True:
            R = cur.fence.round_id
            req = pb.SubmitUpdateRequest(fence=self._newest_fence(cur.fence), client_id=self.cid,
                                         update_hash=update_hash, n_samples=n_k, weight=weight,
                                         base_round=b, bytes_down=len(model_bytes), bytes_up=len(data))
            status = await self._submit(req)
            if status not in ("REJECTED_LATE", "REJECTED_NOT_IN_COHORT", "aborted"):
                break  # placed (ACCEPTED/DUPLICATE), or kept in unacked for R's next RoundStart
            cur = await self._wait_round_after(R)  # R closed (buffer full) or aborted: the next one
        self._event(kind="round", round_id=R, base_round=b, staleness=R - b, status=status,
                    update_hash=update_hash, n=n_k, loss=loss, train_s=train_s, total_s=time.monotonic() - t0,
                    replicas=replicas, bytes_down=len(model_bytes), bytes_up=len(data),
                    malicious=self._attacking(b))
        log.info("%s async: trained on round %d, submitted to %d: %s", self.cid, b, R, status)
        return R

    # ------------------------------------------------------------------ secure aggregation
    async def _sa_begin(self, rs: pb.RoundStart) -> None:
        """SecAgg round 0: fresh keys for this round, advertised to the leader."""
        r, p = rs.fence.round_id, rs.secagg_params
        if r in self.sa or r in self.aborted:
            return
        kw = {}
        if p.neighbours:  # SecAgg+: mask and share only with this client's graph neighbours
            if _SA_NEIGHBOURS:
                kw["neighbours"] = list(p.neighbours)
            else:
                self._event(kind="sa_neighbours_ignored", round_id=r, n=len(p.neighbours))
        sa = SecAggClient(self.cid, r, p.group_id, p.threshold, self.reveals, **kw)
        plus = self.cfg.get("secagg", {}).get("plus", {})
        if plus.get("enabled") and hasattr(sa, "check_graph"):
            # SecAgg+: refuse a graph or threshold that differs from the one implied by the logged group.
            try:
                sa.check_graph(self.seed, sorted(p.group_members), int(plus.get("degree", 0)),
                               plus.get("t_frac"))
            except SecAggAbort as e:
                self._event(kind="sa_graph_refused", round_id=r, reason=str(e))
                return
        self.sa[r] = sa
        self.sa_meta[r] = (p.scale_bits, len(p.group_members))
        self.sa_trained[r] = asyncio.get_running_loop().create_future()
        for old in [k for k in self.sa if k < r - 2]:  # keep a little history for failovers
            self.sa.pop(old, None)
            self.sa_meta.pop(old, None)
            self.sa_trained.pop(old, None)
        c_pk, s_pk = self.sa[r].advertise()
        try:
            ack = await self._call("AdvertiseKeys", pb.AdvertiseKeysRequest(
                fence=rs.fence, client_id=self.cid, c_pk=c_pk, s_pk=s_pk))
            self._event(kind="sa_advertise", round_id=r, status=pb.Status.Name(ack.status))
        except grpc.aio.AioRpcError as e:
            self._event(kind="sa_advertise", round_id=r, status=f"rpc_error:{e.code().name}")

    async def _sa_share_keys(self, msg: pb.KeyRoster) -> None:
        """SecAgg round 1: Shamir-share our secrets to the roster, each share encrypted for its recipient."""
        r = msg.fence.round_id
        sa = self.sa.get(r)
        if sa is None or msg.group_id != sa.group_id:
            return
        roster = {k.client_id: (k.c_pk, k.s_pk) for k in msg.keys}
        try:
            cts = sa.share_keys(roster)
            await self._call("ShareKeys", pb.ShareKeysRequest(
                fence=msg.fence, client_id=self.cid,
                shares=[pb.EncryptedShare(from_client=self.cid, to_client=j, ciphertext=c)
                        for j, c in sorted(cts.items())]))
        except (SecAggAbort, grpc.aio.AioRpcError) as e:
            self._event(kind="sa_share", round_id=r, status=f"failed:{e}")
            return
        if self.sa_drop_round is not None and r >= self.sa_drop_round:
            # In U2 (shares sent) but never uploads: the server must rebuild this client's
            # s_sk from survivors' shares to strip the pairwise masks it leaves behind.
            log.warning("%s: dying after sharing keys in round %d", self.cid, r)
            self._event(kind="crash_after_share", round_id=r)
            os._exit(137)

    async def _sa_submit(self, msg: pb.ShareBundle) -> None:
        """SecAgg round 2: mask the quantized weighted update and upload it."""
        r = msg.fence.round_id
        sa, fut = self.sa.get(r), self.sa_trained.get(r)
        if sa is None or fut is None:
            return
        try:
            delta, n_k, loss, train_s, bytes_down, t0 = await fut
        except asyncio.CancelledError:
            return
        scale, group_size = self.sa_meta[r]
        w = expected_weight(self.cfg, n_k, True)
        x = np.concatenate([delta.numpy().astype(np.float64) * w, [w]])
        q, saturated = quantize(x, scale, group_size, rng(self.seed, "quant", self.cid, r))
        incoming = {s.from_client: s.ciphertext for s in msg.shares if s.to_client == self.cid}
        try:
            y = await asyncio.to_thread(sa.masked_input, incoming, q)
        except (SecAggAbort, ValueError) as e:
            self._event(kind="round", round_id=r, status=f"sa_mask_failed:{e}")
            return
        data = vector_to_bytes(torch.from_numpy(y.view(np.int32)))
        update_hash, replicas = await asyncio.to_thread(self.blobs.put, data, "update")
        if r in self.aborted:
            return
        req = pb.SubmitUpdateRequest(fence=self._newest_fence(msg.fence), client_id=self.cid,
                                     update_hash=update_hash, n_samples=n_k, weight=w, masked=True,
                                     bytes_down=bytes_down, bytes_up=len(data))
        status = await self._submit(req)
        self._event(kind="round", round_id=r, status=status, update_hash=update_hash, n=n_k, loss=loss,
                    train_s=train_s, total_s=time.monotonic() - t0, replicas=replicas, masked=True,
                    saturated=saturated, bytes_down=bytes_down, bytes_up=len(data))
        log.info("%s round %d (masked): %s (train %.1fs, loss %.4f)", self.cid, r, status, train_s, loss)

    async def _sa_unmask(self, msg: pb.UnmaskRequest) -> None:
        """SecAgg round 3: reveal shares, but never both types for one peer (checked and persisted
        before anything is sent, so no leader, old or new, can extract the other type)."""
        r = msg.fence.round_id
        sa = self.sa.get(r)
        if sa is None:
            return
        try:
            b_sh, s_sh = sa.unmask(list(msg.survivors), list(msg.dropouts))
        except RevealRefused as e:
            self._event(kind="reveal_refused", round_id=r, reason=str(e), term=msg.fence.term)
            log.warning("%s refused unmask request for round %d: %s", self.cid, r, e)
            return
        self._event(kind="reveal", round_id=r, term=msg.fence.term, b=sorted(b_sh), s=sorted(s_sh))
        try:
            await self._call("Unmask", pb.UnmaskResponse(
                fence=msg.fence, client_id=self.cid,
                self_mask_shares=[pb.RevealedShare(owner=o, share=s) for o, s in sorted(b_sh.items())],
                key_shares=[pb.RevealedShare(owner=o, share=s) for o, s in sorted(s_sh.items())]))
        except grpc.aio.AioRpcError as e:
            self._event(kind="reveal_send_failed", round_id=r, error=e.code().name)

    DEFINITE = {"ACCEPTED", "DUPLICATE", "REJECTED_LATE", "REJECTED_CONFLICT", "REJECTED_NOT_IN_COHORT",
                "REJECTED_BAD_HASH"}

    async def _submit(self, req: pb.SubmitUpdateRequest, resubmit: bool = False) -> str:
        """Submit under the newest known fence, remembering the request until some leader gives
        a definite answer. If the answer is not definite (REJECTED_STALE_TERM, NOT_LEADER, a lost
        call) and a newer fence for the round arrived meanwhile, resend at once under it;
        otherwise keep it in `unacked` for the next RoundStart of the round (or a reconnect that
        knows a newer fence). Only one update blob is ever submitted per round."""
        r = req.fence.round_id
        if r in self.aborted:
            return "aborted"
        first = self.submitted.setdefault(r, req.update_hash)
        if first != req.update_hash:  # must never happen: it would earn REJECTED_CONFLICT
            self._event(kind="submit_refused", round_id=r, update_hash=req.update_hash, first=first)
            log.error("%s: refusing a second, different update for round %d", self.cid, r)
            return "refused_different_update"
        self.inflight.add(r)
        status = "not_sent"
        try:
            for attempt in range(MAX_REFENCE):
                fence = self._newest_fence(req.fence)
                if fence.term > req.fence.term:
                    new = pb.SubmitUpdateRequest()
                    new.CopyFrom(req)
                    new.fence.CopyFrom(fence)
                    req = new
                self.unacked[r] = req
                try:
                    ack = await self._call("SubmitUpdate", req)
                    status = pb.Status.Name(ack.ack.status)
                    if ack.fence.term:
                        self._see_term(ack.fence.term)
                except grpc.aio.AioRpcError as e:
                    status = f"rpc_error:{e.code().name}"
                if r in self.aborted:  # aborted while the call was out: forget it either way
                    self.unacked.pop(r, None)
                    return status
                if status in self.DEFINITE:
                    self.unacked.pop(r, None)
                    break
                if not self._has_newer_fence(req):
                    break  # wait in unacked for a RoundStart (or reconnect) with a newer fence
                self._event(kind="refence", round_id=r, status=status, old_term=req.fence.term,
                            new_term=self._newest_fence(req.fence).term, attempt=attempt)
        finally:
            self.inflight.discard(r)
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
    root = Path(a.state_dir or cfg["deploy"]["state_dir"])
    # Live observability: this process's records are tagged with its client id.
    emit.configure(root / "obs", node=client_id(a.index), push=(cfg.get("obs") or {}).get("push"))
    asyncio.run(ClientNode(cfg, a.index, root / "clients").run())


if __name__ == "__main__":
    main(sys.argv[1:])
