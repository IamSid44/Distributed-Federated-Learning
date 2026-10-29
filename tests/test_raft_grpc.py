"""Three real Raft nodes over gRPC on localhost: elect, commit, lose the leader, carry on,
and restart a node from disk."""

import asyncio
import socket

import pytest

pytest.importorskip("dfl.proto.raft_pb2", reason="run scripts/gen_proto.py first")

from dfl.coordinator.log import NotLeader  # noqa: E402
from dfl.proto import fl_pb2 as pb  # noqa: E402
from dfl.raft.node import RaftLog  # noqa: E402

H = "a" * 64


def _ports(n):
    out = []
    for _ in range(n):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            out.append(s.getsockname()[1])
    return out


async def _leader(nodes, timeout=5.0):
    end = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < end:
        leaders = [n for n in nodes if n.is_leader]
        if len(leaders) == 1:
            return leaders[0]
        await asyncio.sleep(0.05)
    raise AssertionError("no single leader elected")


def _open(r):
    return pb.RoundCommand(open=pb.OpenRound(round_id=r, base_model_hash=H, cohort=["c0"]))


def _abort(r):
    return pb.RoundCommand(aborted=pb.Aborted(round_id=r, reason="test"))


async def _converged(nodes, timeout=5.0):
    end = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < end:
        snaps = {n.sm.snapshot() for n in nodes}
        if len(snaps) == 1:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("replicas did not converge")


def test_elect_commit_failover_restart(tmp_path):
    async def go():
        ports = _ports(3)
        ids = ["r0", "r1", "r2"]
        addrs = {i: f"127.0.0.1:{p}" for i, p in zip(ids, ports, strict=True)}

        def make(i):
            return RaftLog(i, addrs, {k: f"client-{k}" for k in ids}, tmp_path / i)

        nodes = {i: make(i) for i in ids}
        for i, p in zip(ids, ports, strict=True):
            await nodes[i].start(p)

        leader = await _leader(list(nodes.values()))
        for r in range(3):
            await leader.propose(_open(r))
            await leader.propose(_abort(r))
        await _converged(list(nodes.values()))
        assert all(n.sm.next_round_id == 3 for n in nodes.values())

        # Kill the leader: the survivors elect a new one, keep every committed entry, carry on.
        dead = leader.node_id
        await leader.stop()
        survivors = [n for i, n in nodes.items() if i != dead]
        new = await _leader(survivors)
        assert new.node_id != dead and new.term > leader.term
        await new.propose(_open(3))
        await new.propose(_abort(3))
        await _converged(survivors)
        assert all(n.sm.next_round_id == 4 for n in survivors)

        # A follower refuses proposals and points at the leader.
        follower = next(n for n in survivors if not n.is_leader)
        with pytest.raises(NotLeader) as ei:
            await follower.propose(_open(4))
        assert ei.value.leader_hint == f"client-{new.node_id}"

        # Restart the dead node from its files: it catches up to the same state.
        reborn = make(dead)
        await reborn.start(ports[ids.index(dead)])
        await _converged([*survivors, reborn], timeout=8.0)
        assert reborn.sm.next_round_id == 4

        for n in [*survivors, reborn]:
            await n.stop()

    asyncio.run(go())
