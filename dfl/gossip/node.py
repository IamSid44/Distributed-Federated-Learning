"""A gossip-learning peer process (E14 deployment): AD-PSGD over gRPC with SWIM membership.

    python -m dfl.gossip.node --id 2 --peers p000=127.0.0.1:7300,p001=127.0.0.1:7301,... \
        --config experiments/spec_base.yaml --run-dir runs/<id> [--join p000] [key=value ...]

Peer i trains on client i's shard of the run's split (the same split the emulator uses).
Membership is dfl.gossip.swim driven by a real clock: Ping and PingReq are gRPC calls (not UDP),
so a TCP chaos proxy between peers also hits failure detection. Every outgoing dial goes through
dfl.net.routes.resolve. Learning loop, `gossip.steps` times:

    snapshot x_i, compute a local update on it (gossip.local_steps SGD steps, in a worker thread);
    pick a random ALIVE neighbour j (topology gossip.topology over the peer ids, restricted to
    members SWIM considers alive; any alive member if none of the neighbours is);
    Exchange: stream x_i_sent to j in chunks, receive j's x_j_sent;
        i: x_i += (x_j_sent - x_i_sent) / 2       j: x_j += (x_i_sent - x_j_sent) / 2
    then x_i += update.

Both sides apply the same pairwise correction, so the sum of models is preserved even when
exchanges overlap (all model writes happen on the event-loop thread, so each is atomic). A failed
or timed-out exchange just skips mixing for that step. When done, the peer announces a voluntary
leave (DEAD at its incarnation) and serves for a short linger so in-flight exchanges finish.

Outputs under <run-dir>/gossip/: <id>.jsonl (rows), <id>.json (summary), <id>.safetensors (final model).
`launch_local` (used by `python -m dfl.gossip.run --local N`) starts N peers on localhost, waits,
then evaluates the average of their final models.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import grpc
import numpy as np
import torch

from dfl.common.seeds import derive_seed
from dfl.config import load_config
from dfl.gossip import swim as S
from dfl.gossip.dpsgd import gossip_cfg
from dfl.gossip.topology import build as build_topology
from dfl.proto import gossip_pb2 as gpb
from dfl.proto import gossip_pb2_grpc as grpc_g

try:
    from dfl.net.routes import resolve
except ImportError:  # routes not available: dial logical addresses directly
    def resolve(addr: str) -> str:
        return addr

log = logging.getLogger("dfl.gossip")
CHUNK = 1 << 20
GRPC_OPTIONS = [("grpc.max_send_message_length", 64 << 20), ("grpc.max_receive_message_length", 64 << 20)]


def member_id(i: int) -> str:
    return f"p{i:03d}"


# ---------------------------------------------------------------- proto <-> core
def up_to_pb(u: S.Update) -> gpb.MemberUpdate:
    return gpb.MemberUpdate(member=u.member, addr=u.addr, status=int(u.status), incarnation=u.incarnation)


def up_from_pb(p) -> S.Update:
    return S.Update(p.member, p.addr, S.Status(p.status), int(p.incarnation))


def _ups(ps) -> tuple[S.Update, ...]:
    return tuple(up_from_pb(p) for p in ps if p.status)


def _chunks(me: str, step: int, data: bytes, updates) -> list[gpb.ModelChunk]:
    sha = hashlib.sha256(data).hexdigest()
    out = []
    for off in range(0, max(len(data), 1), CHUNK):
        first, last = off == 0, off + CHUNK >= len(data)
        out.append(gpb.ModelChunk(from_member=me, step=step, data=data[off:off + CHUNK], offset=off, last=last,
                                  sha256=sha if last else "", weight=0.5, codec="none",
                                  total_size=len(data) if first else 0,
                                  updates=[up_to_pb(u) for u in updates] if first else []))
    return out


def _assemble(chunks: list) -> bytes:
    data = b"".join(c.data for c in sorted(chunks, key=lambda c: c.offset))
    if not chunks or not chunks[-1].last or hashlib.sha256(data).hexdigest() != chunks[-1].sha256:
        raise ValueError("incomplete or corrupted model stream")
    return data


class Peer(grpc_g.GossipServicer):
    def __init__(self, idx: int, peers: dict[str, str], cfg: dict, run_dir: Path, device: str = "cpu"):
        from dfl.common.serialize import bytes_to_vector, vector_to_bytes
        from dfl.data.datasets import load_dataset
        from dfl.data.split import split_for_run
        from dfl.interfaces import Shard
        from dfl.plugins.trainers.sgd import SGDTrainer

        self._to_bytes, self._from_bytes = vector_to_bytes, bytes_to_vector
        self.cfg, self.g = cfg, gossip_cfg(cfg)
        self.idx, self.id = idx, member_id(idx)
        self.peers = peers
        self.seed = int(cfg["seed"])
        self.device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        ds = load_dataset(cfg["dataset"]["name"])
        split = split_for_run(cfg, ds.y_train.numpy())
        ix = torch.as_tensor(split.indices[idx])
        self.shard = Shard(f"c{idx:03d}", ds.x_train[ix].to(self.device), ds.y_train[ix].to(self.device))
        n_eval = int(self.g.get("deploy_eval_samples", 2000))
        self.x_test, self.y_test = ds.x_test[:n_eval].to(self.device), ds.y_test[:n_eval].to(self.device)
        tc = dict(cfg["train"])
        bs, ls = int(tc["batch_size"]), int(self.g["local_steps"])
        tc.update(max_local_steps=ls, local_epochs=max(1, -(-ls * bs // max(len(self.shard), 1))))
        self.trainer = SGDTrainer(tc, ds.input_shape[0], ds.num_classes, self.device)
        self.x = self.trainer.init_model(self.seed)
        ids = sorted(peers)
        adj = build_topology(self.g["topology"], len(ids), int(self.g["degree"]), self.seed)
        self.neighbours = [ids[j] for j in np.flatnonzero(adj[ids.index(self.id)])]
        sw = S.SwimConfig.from_cfg(self.g["swim"])
        inc_file = run_dir / "gossip" / f"{self.id}.inc"  # incarnation survives restarts
        inc = int(inc_file.read_text()) + 1 if inc_file.exists() else 0
        inc_file.parent.mkdir(parents=True, exist_ok=True)
        inc_file.write_text(str(inc))
        self.core = S.SwimCore.with_members(self.id, peers, random.Random(derive_seed(self.seed, "swim", self.id, inc)),
                                            sw, inc)
        self.rng = random.Random(derive_seed(self.seed, "gossip_partner", self.id, inc))
        self.out_dir = run_dir / "gossip"
        self.rows = (self.out_dir / f"{self.id}.jsonl").open("a", encoding="utf-8")
        self.stats = {"exchanges": 0, "failed": 0, "served": 0, "bytes_sent": 0, "msgs": 0}
        self._channels: dict[str, grpc.aio.Channel] = {}
        self._tasks: set[asyncio.Task] = set()
        self.step = 0

    # ------------------------------------------------------------------ plumbing
    @staticmethod
    def now() -> int:
        return int(time.monotonic() * 1000)

    def stub(self, member: str) -> grpc_g.GossipStub:
        addr = resolve(self.core.addr_of(member) if member in self.core.members else self.peers[member])
        ch = self._channels.get(addr)
        if ch is None:
            ch = self._channels[addr] = grpc.aio.insecure_channel(addr, options=GRPC_OPTIONS)
        return grpc_g.GossipStub(ch)

    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    def _emit_events(self) -> None:
        for t, kind, member, inc in self.core.take_events():
            log.info("%s: %s %s inc=%d", self.id, kind, member, inc)
            self.rows.write(json.dumps({"event": kind, "member": member, "inc": inc, "t_ms": t,
                                        "unix": time.time()}) + "\n")
            try:
                from dfl.obs import emit

                emit.emit("swim", kind=kind, member=member, incarnation=inc, observer=self.id)
            except Exception:  # observability is optional
                pass

    def pump(self) -> None:
        for dst, msg in self.core.take_messages():
            self.stats["msgs"] += 1
            if isinstance(msg, S.Ping):
                self._spawn(self._send_ping(dst, msg))
            elif isinstance(msg, S.PingReq):
                self._spawn(self._send_pingreq(dst, msg))
            elif isinstance(msg, S.Join):
                self._spawn(self._send_join(dst, msg))
            # Ack and JoinReply only ever answer an RPC, inside the handlers below
        self._emit_events()

    async def _send_ping(self, dst: str, m: S.Ping) -> None:
        sw = self.core.cfg
        req = gpb.PingRequest(from_member=self.id, seq=m.seq, updates=[up_to_pb(u) for u in m.updates])
        try:
            rep = await self.stub(dst).Ping(req, timeout=sw.ping_timeout_ms / 1000)
        except grpc.aio.AioRpcError:
            return
        self.core.receive(self.now(), dst, S.Ack(rep.seq, _ups(rep.updates)))
        self.pump()

    async def _send_pingreq(self, dst: str, m: S.PingReq) -> None:
        sw = self.core.cfg
        wait = max(sw.ping_timeout_ms, sw.period_ms - sw.ping_timeout_ms - 50)
        req = gpb.PingReqRequest(from_member=self.id, seq=m.seq, target=m.target, target_addr=m.target_addr,
                                 timeout_ms=wait, updates=[up_to_pb(u) for u in m.updates])
        try:
            rep = await self.stub(dst).PingReq(req, timeout=wait / 1000 + 0.2)
        except grpc.aio.AioRpcError:
            return
        self.core.merge_all(self.now(), _ups(rep.updates))
        if rep.ack:
            self.core.indirect_ack(m.seq)
        self.pump()

    async def _send_join(self, dst: str, m: S.Join) -> None:
        for _ in range(5):
            try:
                rep = await self.stub(dst).Join(gpb.JoinRequest(member=self.id, addr=self.core.addr,
                                                                incarnation=self.core.incarnation), timeout=2.0)
                self.core.receive(self.now(), dst, S.JoinReply(_ups(rep.members)))
                self.pump()
                return
            except grpc.aio.AioRpcError:
                await asyncio.sleep(0.5)

    # ------------------------------------------------------------------ RPC handlers
    async def Ping(self, request, context):  # noqa: N802
        self.core.receive(self.now(), request.from_member, S.Ping(request.seq, _ups(request.updates)))
        reply = None
        rest = []
        for dst, out in self.core.take_messages():
            if reply is None and dst == request.from_member and isinstance(out, S.Ack):
                reply = out
            else:
                rest.append((dst, out))
        self.core._out.extend(rest)
        self.pump()
        if reply is None:  # we have left the group: stay silent
            await context.abort(grpc.StatusCode.UNAVAILABLE, "left")
        return gpb.PingReply(from_member=self.id, seq=reply.seq, ack=True, updates=[up_to_pb(u) for u in reply.updates])

    async def PingReq(self, request, context):  # noqa: N802
        if self.core.left:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "left")
        now = self.now()
        self.core.merge_all(now, _ups(request.updates))
        if request.target not in self.core.members and request.target != self.id:
            self.core.merge(now, S.Update(request.target, request.target_addr, S.Status.ALIVE, 0))
        ack = False
        try:
            rep = await self.stub(request.target).Ping(
                gpb.PingRequest(from_member=self.id, seq=0, updates=[up_to_pb(u) for u in self.core.piggyback()]),
                timeout=max(request.timeout_ms, 50) / 1000)
            self.core.merge_all(self.now(), _ups(rep.updates))
            ack = True
        except grpc.aio.AioRpcError:
            pass
        self.pump()
        return gpb.PingReply(from_member=self.id, seq=request.seq, ack=ack,
                             updates=[up_to_pb(u) for u in self.core.piggyback()])

    async def Join(self, request, context):  # noqa: N802
        self.core.receive(self.now(), request.member,
                          S.Join(S.Update(request.member, request.addr, S.Status.ALIVE, request.incarnation)))
        members: tuple = ()
        rest = []
        for dst, out in self.core.take_messages():
            if dst == request.member and isinstance(out, S.JoinReply):
                members = out.members
            else:
                rest.append((dst, out))
        self.core._out.extend(rest)
        self.pump()
        return gpb.JoinReply(ok=bool(members), members=[up_to_pb(u) for u in members])

    async def Exchange(self, request_iterator, context):  # noqa: N802
        chunks = [c async for c in request_iterator]
        data = _assemble(chunks)
        src = chunks[0].from_member
        self.core.merge_all(self.now(), _ups(chunks[0].updates))
        theirs = self._from_bytes(data, self.device)
        mine = self.x.clone()
        self.x = self.x + (theirs - mine) / 2  # no await between read and write: atomic on the loop
        payload = self._to_bytes(mine)
        self.stats["served"] += 1
        self.stats["bytes_sent"] += len(payload)
        log.debug("%s: served exchange from %s", self.id, src)
        for c in _chunks(self.id, self.step, payload, self.core.piggyback()):
            yield c

    # ------------------------------------------------------------------ learning
    def _partner(self) -> str | None:
        alive = set(self.core.alive_members())
        cands = [m for m in self.neighbours if m in alive] or sorted(alive)
        return self.rng.choice(cands) if cands else None

    async def _exchange(self, j: str) -> bool:
        sent = self.x.clone()
        payload = self._to_bytes(sent)
        chunks = _chunks(self.id, self.step, payload, self.core.piggyback())

        async def gen():
            for c in chunks:
                yield c

        timeout = 2.0 + 4 * len(payload) / 12.5e6
        try:
            call = self.stub(j).Exchange(gen(), timeout=timeout)
            got = [c async for c in call]
            theirs = self._from_bytes(_assemble(got), self.device)
        except (grpc.aio.AioRpcError, ValueError):
            self.stats["failed"] += 1
            return False
        self.core.merge_all(self.now(), _ups(got[0].updates))
        self.x = self.x + (theirs - sent) / 2
        self.stats["exchanges"] += 1
        self.stats["bytes_sent"] += len(payload)
        return True

    async def learn(self) -> None:
        from dfl.interfaces import RoundContext

        steps = int(self.g["steps"])
        every = int(self.cfg["eval"]["every"])
        for t in range(steps):
            self.step = t
            snap = self.x.clone()
            ctx = RoundContext(t, self.seed, snap, self.cfg, client_id=self.shard.client_id, n_samples=len(self.shard))
            delta, _, loss = await asyncio.to_thread(self.trainer.train, snap, self.shard, ctx)
            j = self._partner()
            ok = await self._exchange(j) if j is not None else False
            self.x = self.x + delta
            row = {"step": t + 1, "partner": j, "exchanged": ok, "train_loss": loss, "unix": time.time(),
                   "alive_view": len(self.core.alive_members()) + 1, "incarnation": self.core.incarnation, **self.stats}
            if (t + 1) % every == 0 or t + 1 == steps:
                m = await asyncio.to_thread(self.trainer.evaluate, self.x.clone(), self.x_test, self.y_test)
                row["test_acc"] = m["accuracy"]
            self.rows.write(json.dumps(row) + "\n")
            self.rows.flush()

    async def _await_peers(self, timeout_s: float) -> None:
        """Static bootstrap: wait until every peer answers (they start at different speeds), so SWIM
        does not begin by suspecting peers that are still loading their data."""
        pending = set(self.peers) - {self.id}
        deadline = time.monotonic() + timeout_s
        while pending and time.monotonic() < deadline:
            for m in sorted(pending):
                try:
                    await self.stub(m).Ping(gpb.PingRequest(from_member=self.id, seq=0), timeout=0.5)
                    pending.discard(m)
                except grpc.aio.AioRpcError:
                    pass
            if pending:
                await asyncio.sleep(0.2)
        self.core.take_messages()  # acks to the bootstrap pings carry nothing we need

    async def tick_loop(self) -> None:
        while True:
            self.core.tick(self.now())
            self.pump()
            await asyncio.sleep(0.01)

    async def main(self, port: int, join: str | None, linger_s: float) -> dict:
        server = grpc.aio.server(options=GRPC_OPTIONS)
        grpc_g.add_GossipServicer_to_server(self, server)
        server.add_insecure_port(f"0.0.0.0:{port}")
        await server.start()
        if join:
            self.core.join(join, self.peers[join])
        else:
            await self._await_peers(float(self.cfg["deploy"].get("start_timeout_s", 120.0)))
        ticker = asyncio.create_task(self.tick_loop())
        t0 = time.time()
        await self.learn()
        self.core.leave(self.now())
        self.pump()
        await asyncio.sleep(linger_s)
        ticker.cancel()
        await server.stop(grace=0.5)
        for ch in self._channels.values():
            await ch.close()
        acc = self.trainer.evaluate(self.x, self.x_test, self.y_test)["accuracy"]
        summary = {"member": self.id, "steps": self.step + 1, "wall_s": time.time() - t0, "final_test_acc": acc,
                   "incarnation": self.core.incarnation, **self.stats}
        (self.out_dir / f"{self.id}.safetensors").write_bytes(self._to_bytes(self.x))
        (self.out_dir / f"{self.id}.json").write_text(json.dumps(summary, indent=1))
        self.rows.close()
        return summary


def parse_peers(s: str) -> dict[str, str]:
    return dict(p.split("=", 1) for p in s.split(",") if p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--peers", required=True, help="p000=host:port,p001=host:port,...")
    ap.add_argument("--config")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--join", help="member id to join through (a restarted peer)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--linger-s", type=float, default=2.0)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    logging.basicConfig(level=os.environ.get("DFL_LOG", "WARNING"), format="%(asctime)s %(name)s %(message)s")
    cfg = load_config(a.config, a.overrides)
    peers = parse_peers(a.peers)
    me = member_id(a.id)
    port = int(peers[me].rpartition(":")[2])
    try:
        from dfl.obs import emit

        emit.configure(Path(a.run_dir) / "obs", node=me)
    except Exception:
        pass
    peer = Peer(a.id, peers, cfg, Path(a.run_dir), a.device)
    s = asyncio.run(peer.main(port, a.join, a.linger_s))
    print(json.dumps(s), flush=True)
    return 0


def launch_local(n: int, config: str | None, overrides: list[str], base_port: int = 7300,
                 timeout_s: float = 600.0) -> int:
    """N peers on localhost; afterwards evaluate the average of their final models."""
    from dfl.common.serialize import bytes_to_vector
    from dfl.data.datasets import load_dataset
    from dfl.plugins.trainers.sgd import SGDTrainer
    from dfl.runs import Run

    cfg = load_config(config, [*overrides, f"clients.n={n}"])
    cfg = {**cfg, "name": f"{cfg['name']}_gossip_deploy", "gossip": gossip_cfg(cfg)}
    run = Run(cfg)
    peers = {member_id(i): f"127.0.0.1:{base_port + i}" for i in range(n)}
    peer_arg = ",".join(f"{k}={v}" for k, v in peers.items())
    procs = []
    for i in range(n):
        argv = [sys.executable, "-m", "dfl.gossip.node", "--id", str(i), "--peers", peer_arg, "--run-dir",
                str(run.dir)]
        if config:
            argv += ["--config", config]
        log_f = (run.dir / f"{member_id(i)}.log").open("w")
        procs.append((subprocess.Popen([*argv, *overrides, f"clients.n={n}"], stdout=log_f,
                                       stderr=subprocess.STDOUT), log_f))
    deadline = time.time() + timeout_s
    codes = []
    for p, f in procs:
        try:
            codes.append(p.wait(timeout=max(1.0, deadline - time.time())))
        except subprocess.TimeoutExpired:
            p.kill()
            codes.append(-9)
        f.close()
    summaries = []
    for i in range(n):
        f = run.dir / "gossip" / f"{member_id(i)}.json"
        if f.exists():
            summaries.append(json.loads(f.read_text()))
    models = [bytes_to_vector((run.dir / "gossip" / f"{s['member']}.safetensors").read_bytes()) for s in summaries]
    result: dict = {"exit_codes": codes, "peers": summaries}
    if models:
        ds = load_dataset(cfg["dataset"]["name"])
        tr = SGDTrainer(cfg["train"], ds.input_shape[0], ds.num_classes, "cpu")
        stack = torch.stack(models)
        mean = stack.mean(0)
        result["mean_model_acc"] = tr.evaluate(mean, ds.x_test, ds.y_test)["accuracy"]
        result["consensus"] = float(((stack - mean) ** 2).sum(1).mean())
        result["peer_acc_mean"] = float(np.mean([s["final_test_acc"] for s in summaries]))
        result["exchanges"] = int(sum(s["exchanges"] for s in summaries))
        result["failed_exchanges"] = int(sum(s["failed"] for s in summaries))
    run.finish(**{k: v for k, v in result.items() if k != "peers"})
    print(json.dumps({k: v for k, v in result.items() if k != "peers"}, indent=1))
    print(f"-> {run.dir}")
    return 0 if all(c == 0 for c in codes) and len(summaries) == n else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
