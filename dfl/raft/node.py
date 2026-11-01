"""Raft over gRPC: drives the pure RaftCore with a real clock and real sockets, and
exposes it to the coordinator as a ReplicatedLog.

Each RPC carries one Raft message. A request is fed to the core and the core's
reply to the sender becomes the RPC response; replies coming back on our own
outgoing calls are fed to the core as messages from that peer. A lost or timed
out call is simply a lost message, which Raft already tolerates.

`propose` resolves only when the entry is committed and applied to the round
state machine, and only if the entry committed at that index is the one this
leader proposed. If leadership is lost first, the caller gets NotLeader and
must not assume the command took effect; the new leader recovers from the log.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time

import grpc

from dfl.common.routes import route
from dfl.coordinator.log import NotLeader, ReplicatedLog
from dfl.coordinator.state import RoundStateMachine
from dfl.proto import fl_pb2 as pb
from dfl.proto import raft_pb2 as rpb
from dfl.proto import raft_pb2_grpc as rrpc
from dfl.raft.core import (
    AppendEntries,
    AppendReply,
    Entry,
    Message,
    RaftConfig,
    RaftCore,
    RequestVote,
    Role,
    VoteReply,
)
from dfl.raft.storage import FileStorage

log = logging.getLogger("dfl.raft")


# ---------------------------------------------------------------- proto <-> core
def to_proto(m: Message):
    if isinstance(m, RequestVote):
        return rpb.RequestVoteRequest(term=m.term, candidate_id=m.candidate, last_log_index=m.last_log_index,
                                      last_log_term=m.last_log_term)
    if isinstance(m, AppendEntries):
        return rpb.AppendEntriesRequest(
            term=m.term, leader_id=m.leader, prev_log_index=m.prev_index, prev_log_term=m.prev_term,
            entries=[rpb.LogEntry(term=e.term, index=m.prev_index + 1 + i, command=e.command)
                     for i, e in enumerate(m.entries)],
            leader_commit=m.leader_commit)
    if isinstance(m, VoteReply):
        return rpb.RequestVoteReply(term=m.term, vote_granted=m.granted)
    if isinstance(m, AppendReply):
        return rpb.AppendEntriesReply(term=m.term, success=m.success, match_index=m.match_index,
                                      conflict_index=m.conflict_index, conflict_term=m.conflict_term)
    raise TypeError(m)


def from_proto(p) -> Message:
    if isinstance(p, rpb.RequestVoteRequest):
        return RequestVote(p.term, p.candidate_id, p.last_log_index, p.last_log_term)
    if isinstance(p, rpb.AppendEntriesRequest):
        return AppendEntries(p.term, p.leader_id, p.prev_log_index, p.prev_log_term,
                             tuple(Entry(e.term, e.command) for e in p.entries), p.leader_commit)
    if isinstance(p, rpb.RequestVoteReply):
        return VoteReply(p.term, p.vote_granted)
    if isinstance(p, rpb.AppendEntriesReply):
        return AppendReply(p.term, p.success, p.match_index, p.conflict_index, p.conflict_term)
    raise TypeError(p)


class RaftLog(ReplicatedLog, rrpc.RaftServicer):
    """One coordinator replica's Raft node.

    raft_addrs:   node_id -> host:port of every replica's Raft service (including this one)
    client_addrs: node_id -> host:port clients use, for NOT_LEADER hints
    """

    def __init__(self, node_id: str, raft_addrs: dict[str, str], client_addrs: dict[str, str],
                 state_dir, cfg: RaftConfig | None = None, rpc_timeout_s: float = 0.5,
                 propose_timeout_s: float = 10.0):
        self.node_id = node_id
        self.raft_addrs = raft_addrs
        self.client_addrs = client_addrs
        self.storage = FileStorage(state_dir)
        self.core = RaftCore(node_id, list(raft_addrs), self.storage, random.Random(), cfg or RaftConfig())
        self.sm = RoundStateMachine()
        self.rpc_timeout_s = rpc_timeout_s
        self.propose_timeout_s = propose_timeout_s
        self._pending: dict[int, tuple[int, asyncio.Future]] = {}
        self._channels = {p: grpc.aio.insecure_channel(route(a)) for p, a in raft_addrs.items() if p != node_id}
        self._stubs = {p: rrpc.RaftStub(ch) for p, ch in self._channels.items()}
        self._server: grpc.aio.Server | None = None
        self._ticker: asyncio.Task | None = None
        self.role_changed = asyncio.Event()
        self._last_role = self.core.role
        self.isolated = False  # test hook: drop all Raft traffic in and out

    # ------------------------------------------------------------------ ReplicatedLog
    @property
    def term(self) -> int:
        return self.core.term

    @property
    def is_leader(self) -> bool:
        return self.core.role == Role.LEADER

    @property
    def leader_hint(self) -> str:
        lid = self.core.leader_id
        return self.client_addrs.get(lid, "") if lid else ""

    async def propose(self, cmd: pb.RoundCommand) -> int:
        if not self.is_leader:
            raise NotLeader(self.leader_hint)
        idx = self.core.propose(cmd.SerializeToString())
        fut = asyncio.get_running_loop().create_future()
        self._pending[idx] = (self.core.term, fut)
        self._pump()
        try:
            return await asyncio.wait_for(fut, self.propose_timeout_s)
        except TimeoutError as e:
            self._pending.pop(idx, None)
            raise NotLeader(self.leader_hint) from e

    # ------------------------------------------------------------------ lifecycle
    async def start(self, port: int) -> None:
        self._server = grpc.aio.server()
        rrpc.add_RaftServicer_to_server(self, self._server)
        self._server.add_insecure_port(f"0.0.0.0:{port}")
        await self._server.start()
        self._ticker = asyncio.create_task(self._tick_loop())
        log.info("raft %s on :%d term=%d log=%d", self.node_id, port, self.term, self.core.last_index)

    async def stop(self) -> None:
        if self._ticker:
            self._ticker.cancel()
        if self._server:
            await self._server.stop(grace=0.2)
        for ch in self._channels.values():
            await ch.close()
        self.storage.close()

    @staticmethod
    def _now() -> int:
        return int(time.monotonic() * 1000)

    async def _tick_loop(self) -> None:
        while True:
            self.core.tick(self._now())
            self._pump()
            await asyncio.sleep(0.01)

    # ------------------------------------------------------------------ message plumbing
    def _pump(self) -> None:
        for dst, msg in self.core.take_messages():
            if isinstance(msg, (RequestVote, AppendEntries)):
                asyncio.create_task(self._send(dst, msg))
            # Replies are returned as RPC responses in _handle; none should reach here.
        for idx, entry in self.core.take_committed():
            if entry.command:
                self.sm.apply(idx, pb.RoundCommand.FromString(entry.command))
            waiter = self._pending.pop(idx, None)
            if waiter is not None:
                term, fut = waiter
                if not fut.done():
                    if entry.term == term:
                        fut.set_result(idx)
                    else:  # our entry was overwritten by another leader's
                        fut.set_exception(NotLeader(self.leader_hint))
        if self.core.role != self._last_role:
            log.info("raft %s: %s -> %s (term %d)", self.node_id, self._last_role, self.core.role, self.term)
            self._last_role = self.core.role
            self.role_changed.set()
        if self.core.role != Role.LEADER and self._pending:
            for _idx, (_t, fut) in list(self._pending.items()):
                if not fut.done():
                    fut.set_exception(NotLeader(self.leader_hint))
            self._pending.clear()

    async def _send(self, dst: str, msg: Message) -> None:
        if self.isolated:
            return
        stub = self._stubs[dst]
        try:
            if isinstance(msg, RequestVote):
                reply = await stub.RequestVote(to_proto(msg), timeout=self.rpc_timeout_s)
            else:
                reply = await stub.AppendEntries(to_proto(msg), timeout=self.rpc_timeout_s)
        except grpc.aio.AioRpcError:
            return  # a lost message
        if self.isolated:
            return
        self.core.receive(self._now(), dst, from_proto(reply))
        self._pump()

    def _handle(self, src: str, msg: Message, context):
        if self.isolated:
            return None
        self.core.receive(self._now(), src, msg)
        reply = None
        rest = []
        for dst, out in self.core.take_messages():
            if reply is None and dst == src and isinstance(out, (VoteReply, AppendReply)):
                reply = out
            else:
                rest.append((dst, out))
        self.core._out.extend(rest)  # re-queue anything else for _pump
        self._pump()
        return reply

    async def RequestVote(self, request, context):  # noqa: N802
        reply = self._handle(request.candidate_id, from_proto(request), context)
        if reply is None:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "isolated")
        return to_proto(reply)

    async def AppendEntries(self, request, context):  # noqa: N802
        reply = self._handle(request.leader_id, from_proto(request), context)
        if reply is None:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "isolated")
        return to_proto(reply)
