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
import numpy as np
import torch

from dfl.blobstore.pool import BlobPool
from dfl.common.routes import route
from dfl.common.seeds import rng, set_global_determinism
from dfl.common.serialize import bytes_to_vector, vector_to_bytes
from dfl.config import config_hash, load_config
from dfl.data.split import client_id
from dfl.interfaces import RoundContext
from dfl.plugins.attacks import NEEDS_BENIGN_STATS, build_attack, malicious_indices
from dfl.proto import fl_pb2 as pb
from dfl.proto import fl_pb2_grpc as rpc
from dfl.secagg.protocol import RevealRefused, RevealStore, SecAggAbort, SecAggClient, quantize
from dfl.workloads import client_workload, expected_weight, staleness_scale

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

        dev = self.dcfg["client_device"]
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.trainer, self.shard, self.device = client_workload(cfg, index, dev)  # this client's data only

        sim = cfg["sim"]
        ac = cfg["attack"]
        self.attack = None  # Byzantine client (demo act 4): poisons its data and/or its update
        if index in malicious_indices(ac, int(cfg["clients"]["n"]), self.seed):
            if ac["name"] in NEEDS_BENIGN_STATS:
                raise ValueError(f"attack {ac['name']!r} needs the honest updates' statistics; emulation only")
            nc = int(self.shard.y.max()) + 1 if self.shard.y.dtype == torch.long else 10
            self.attack = build_attack(ac, int(cfg["clients"]["n"]), 1, nc)
        self.attack_start = int(ac.get("start_round", 0))
        self.slowdown = float({int(k): v for k, v in (sim.get("slowdown") or {}).items()}.get(index, 1.0))
        self.crash_round = {int(k): int(v) for k, v in (sim.get("crash") or {}).items()}.get(index)
        drops = sim.get("sa_drop_after_share") or {}
        self.sa_drop_round = {int(k): int(v) for k, v in drops.items()}.get(index)
        self.dropout_prob = float(sim.get("dropout_prob", 0.0))

        self.blobs = BlobPool(self.dcfg["blobs"])
        self.state_path = state_dir / f"{self.cid}.json"
        self.events_path = state_dir / f"{self.cid}.jsonl"
        state_dir.mkdir(parents=True, exist_ok=True)
        st = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.highest_term = int(st.get("highest_term", 0))
        self.busy: set[int] = set()
        # Async (FedBuff): train back to back on the newest model, submit to the newest round.
        self.async_mode = bool(cfg["async"]["enabled"])
        self._latest_rs: pb.RoundStart | None = None
        self._new_round = asyncio.Event()
        self._async_task: asyncio.Task | None = None
        # One round at a time: the trainer owns a single model object.
        self.round_lock = asyncio.Lock()
        self.newest_round = -1          # highest round id announced by the leader
        # round_id -> submission with no definite answer yet (lost reply, NOT_LEADER, failover)
        self.unacked: dict[int, pb.SubmitUpdateRequest] = {}
        # Every submission of a round that has not closed yet, ACCEPTED ones included: an
        # acceptance is final only once the round commits. If the leader that accepted it dies
        # before its log entry commits, the next leader resumes the round without it, so the
        # update is offered again (the leader answers DUPLICATE if it did survive).
        self.sent: dict[int, pb.SubmitUpdateRequest] = {}
        self.abandon_stale = bool(self.dcfg.get("abandon_stale", False))
        # Secure aggregation: per-round protocol state, and the persistent reveal record (C7).
        self.sa: dict[int, SecAggClient] = {}
        self.sa_meta: dict[int, tuple[int, int]] = {}
        self.sa_trained: dict[int, asyncio.Future] = {}
        self.reveals = RevealStore(state_dir / f"{self.cid}.reveals.json")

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
            ch = grpc.aio.insecure_channel(route(addr))  # via a fault proxy under the chaos engine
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
            pending = {**self.sent, **self.unacked}  # open rounds whose fate is not final
            for req in pending.values():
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
            for old_r in [k for k in self.sent if k < r]:  # a newer round opened: those closed
                self.sent.pop(old_r, None)
            if self.async_mode:
                if self._latest_rs is None or r >= self._latest_rs.fence.round_id:
                    self._latest_rs = msg
                    self._new_round.set()
                if self._async_task is None or self._async_task.done():
                    self._async_task = asyncio.create_task(self._async_loop())
            elif self.cid in msg.cohort and r not in self.busy:
                self.busy.add(r)
                asyncio.create_task(self._do_round(msg))
            elif r in self.unacked or r in self.sent:
                # A new leader re-announced a round we already trained for: resubmit the same
                # update under the new fence. The leader answers ACCEPTED or DUPLICATE, never
                # counts it twice.
                old = self.unacked.get(r) or self.sent[r]
                req = pb.SubmitUpdateRequest()
                req.CopyFrom(old)
                req.fence.CopyFrom(msg.fence)
                asyncio.create_task(self._submit(req, resubmit=True))
        elif kind == "key_roster":
            asyncio.create_task(self._sa_share_keys(msg))
        elif kind == "share_bundle":
            asyncio.create_task(self._sa_submit(msg))
        elif kind == "unmask_request":
            asyncio.create_task(self._sa_unmask(msg))
        elif kind == "round_committed":
            for old_r in [k for k in self.sent if k <= msg.fence.round_id]:
                self.sent.pop(old_r, None)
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
        if rs.secagg:
            await self._sa_begin(rs)  # advertise keys right away; training runs meanwhile
        async with self.round_lock:
            if r < self.newest_round:
                # A newer round was announced while this one waited behind a slow one: it is
                # certainly late, so do not even start. (The round in flight still finishes and
                # submits, and the leader rejects it as late; that is the behaviour E4 measures.)
                self._event(kind="round", round_id=r, status="skipped_superseded")
                if r in self.sa_trained:
                    self.sa_trained[r].cancel()
                return
            await self._train_and_submit(rs)

    async def _async_loop(self) -> None:
        """FedBuff client: train on the newest model, submit s(tau) * delta to the newest open round
        (tau = rounds that closed while it trained), then start again once a newer model exists."""
        while True:
            rs = self._latest_rs
            b = rs.fence.round_id
            t0 = time.monotonic()
            model_bytes = await asyncio.to_thread(self.blobs.get, rs.model_hash)
            model = bytes_to_vector(model_bytes, self.device)
            ctx = RoundContext(b, self.seed, model, self.cfg, client_id=self.cid, n_samples=len(self.shard))
            t_train = time.monotonic()
            delta, n_k, loss = await asyncio.to_thread(self.trainer.train, model, self.shard, ctx)
            train_s = time.monotonic() - t_train
            if self.slowdown > 1.0:
                await asyncio.sleep((self.slowdown - 1.0) * train_s)
            uploaded: dict[int, tuple[str, int, int]] = {}  # staleness -> blob of the scaled update
            while True:
                cur = self._latest_rs
                tau = cur.fence.round_id - b
                if tau not in uploaded:
                    data = vector_to_bytes((delta * staleness_scale(tau)).cpu())
                    h, reps = await asyncio.to_thread(self.blobs.put, data, "update")
                    uploaded[tau] = (h, reps, len(data))
                update_hash, replicas, n_up = uploaded[tau]
                req = pb.SubmitUpdateRequest(
                    fence=cur.fence, client_id=self.cid, update_hash=update_hash, n_samples=n_k,
                    weight=expected_weight(self.cfg, n_k, False), base_round=b,
                    bytes_down=len(model_bytes), bytes_up=n_up)
                self._new_round.clear()
                status = await self._submit(req)
                if status != "REJECTED_LATE":
                    break
                if self._latest_rs.fence.round_id == cur.fence.round_id:
                    await self._new_round.wait()  # that round just closed: wait for the next one
            self._event(kind="round", round_id=cur.fence.round_id, base_round=b, staleness=tau, status=status,
                        update_hash=update_hash, n=n_k, loss=loss, train_s=train_s,
                        total_s=time.monotonic() - t0, replicas=replicas, bytes_down=len(model_bytes),
                        bytes_up=n_up)
            log.info("%s async: trained on round %d, submitted to %d (staleness %d): %s", self.cid, b,
                     cur.fence.round_id, tau, status)
            while self._latest_rs.fence.round_id <= b:  # nothing newer to train on yet
                self._new_round.clear()
                await self._new_round.wait()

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
        attacking = self.attack is not None and r >= self.attack_start
        shard = self.attack.poison_shard(self.shard, ctx) if attacking else self.shard
        delta, n_k, loss = await asyncio.to_thread(self.trainer.train, model, shard, ctx)
        if attacking:
            delta = self.attack.corrupt(delta, shard, ctx)
        train_s = time.monotonic() - t_train
        if self.slowdown > 1.0:  # a slower device takes proportionally longer
            await asyncio.sleep((self.slowdown - 1.0) * train_s)
        if self.abandon_stale and self.newest_round > r:
            self._event(kind="round", round_id=r, status="abandoned_stale", train_s=train_s)
            if r in self.sa_trained:
                self.sa_trained[r].cancel()
            return
        if rs.secagg:  # the masked upload happens once the ShareBundle arrives
            self.sa_trained[r].set_result((delta.cpu(), n_k, loss, train_s, len(model_bytes), t0))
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
        wait = getattr(self.trainer, "lock_wait_s", 0.0)  # FedLoRA: time queued for the shared GPU
        log.info("%s round %d: %s (train %.1fs incl. %.1fs GPU wait, loss %.4f)", self.cid, r, status, train_s,
                 wait, loss)

    # ------------------------------------------------------------------ secure aggregation
    async def _sa_begin(self, rs: pb.RoundStart) -> None:
        """SecAgg round 0: fresh keys for this round, advertised to the leader."""
        r, p = rs.fence.round_id, rs.secagg_params
        if r in self.sa:
            return
        self.sa[r] = SecAggClient(self.cid, r, p.group_id, p.threshold, self.reveals)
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
        w = (float(n_k) if self.cfg["aggregation"]["weighting"] == "samples" else 1.0) \
            / float(self.cfg["secagg"]["weight_ref"])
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
        req = pb.SubmitUpdateRequest(fence=msg.fence, client_id=self.cid, update_hash=update_hash,
                                     n_samples=n_k, weight=w, masked=True, bytes_down=bytes_down,
                                     bytes_up=len(data))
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
        """Submit, remembering the request until some leader gives a definite answer.
        NOT_LEADER, a stale-term rejection or a lost call keep it for resubmission once the
        client has found the new leader."""
        r = req.fence.round_id
        self.unacked[r] = req
        self.sent[r] = req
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
