"""Byzantine clients in deployment: the malicious set matches the emulator's, a malicious client
poisons/corrupts its update from attack.start_round on, and the leader logs the backdoor's ASR."""

import asyncio
import hashlib
import time

import pytest
import torch

pytest.importorskip("dfl.proto.fl_pb2", reason="run scripts/gen_proto.py first")

from test_client_fencing import FakeStub, make_node  # noqa: E402
from test_failover_fixes import make_coord, open_round, submit  # noqa: E402

from dfl.common.seeds import rng  # noqa: E402
from dfl.common.serialize import vector_to_bytes  # noqa: E402
from dfl.config import load_config  # noqa: E402
from dfl.coordinator import server as srv  # noqa: E402
from dfl.coordinator.log import LocalLog  # noqa: E402
from dfl.interfaces import RoundContext  # noqa: E402
from dfl.plugins.attacks import malicious_indices  # noqa: E402
from dfl.proto import fl_pb2 as pb  # noqa: E402


def test_malicious_set_is_the_emulators_or_the_explicit_list():
    ac = {"name": "sign_flip", "fraction": 0.3, "params": {}, "start_round": 0, "clients": None}
    emulated = {int(i) for i in rng(7, "malicious").choice(10, size=3, replace=False)}  # as sync.py
    assert malicious_indices(ac, 10, 7) == emulated
    assert malicious_indices({**ac, "clients": [1, 4]}, 10, 7) == {1, 4}
    assert malicious_indices({**ac, "name": "none"}, 10, 7) == set()
    with pytest.raises(ValueError):
        load_config(None, ["clients.n=5", "attack.clients=[7]"])


class EchoTrainer:
    num_classes = 10

    def __init__(self):
        self.labels = []

    def train(self, model, shard, ctx):
        self.labels.append(shard.y.clone())
        return torch.ones_like(model), len(shard), 0.1


def _cfg(attack):
    return {"aggregation": {"weighting": "samples"}, "round": {"min_participants": 1},
            "secagg": {"weight_ref": 1.0}, "clients": {"n": 4}, "attack": attack}


def test_malicious_client_poisons_and_corrupts_from_start_round(tmp_path):
    async def go():
        n = make_node(tmp_path, FakeStub(lambda req: pb.ACCEPTED), EchoTrainer())
        n.cfg = _cfg({"name": "sign_flip", "fraction": 0.0, "params": {"scale": 2.0}, "start_round": 1,
                      "clients": [0]})
        n._setup_attack(n.cfg, 0)
        assert n.attack is not None and n.attack_start == 1
        model = torch.zeros(4)
        ctx = lambda r: RoundContext(r, 0, model, n.cfg, client_id=n.cid, n_samples=8)  # noqa: E731
        d0, _, _ = await n._local_train(model, 0, ctx(0))
        d1, _, _ = await n._local_train(model, 1, ctx(1))
        assert torch.equal(d0, torch.ones(4))  # before start_round: honest
        assert torch.equal(d1, -2.0 * torch.ones(4))  # then: sign flipped and scaled
        # A data-poisoning attack changes what the trainer sees.
        n.trainer = EchoTrainer()
        n.cfg["attack"] = {"name": "label_flip", "fraction": 0.0, "params": {}, "start_round": 0, "clients": [0]}
        n._setup_attack(n.cfg, 0)
        await n._local_train(model, 0, ctx(0))
        assert torch.equal(n.trainer.labels[0], 9 - n.shard.y)
        # An honest client (index 1) never attacks; a colluding attack is emulation-only.
        n._setup_attack(n.cfg, 1)
        assert n.attack is None
        n.cfg["attack"] = {**n.cfg["attack"], "name": "alie"}
        with pytest.raises(ValueError):
            n._setup_attack(n.cfg, 0)

    asyncio.run(go())


class TriggerProbe:
    """Classifies an image as the backdoor target iff its trigger pixel is lit."""

    def __init__(self, target, value):
        self.target, self.value = target, value

    def evaluate(self, model, x, y):
        pred = torch.where(x[:, 0, -2, -2] == self.value, self.target, -1)
        return {"loss": 0.0, "accuracy": float((pred == y).float().mean())}


def test_leader_logs_asr_for_a_backdoor_run(tmp_path):
    async def go():
        rlog = LocalLog(tmp_path)
        c = make_coord(rlog, ["eval.every=1", "attack.name=backdoor", "attack.clients=[0]",
                              "attack.params={target: 1, trigger_size: 2}"])
        g = torch.Generator().manual_seed(0)
        c.x_test = torch.rand(40, 1, 8, 8, generator=g)
        c.y_test = torch.arange(40) % 4
        c.asr_set = c._asr_set()
        x_asr, y_asr = c.asr_set
        assert len(x_asr) == 30 and bool((y_asr == 1).all())  # target-class images left out
        value = float(c.x_test.max())
        assert bool((x_asr[:, 0, -3:-1, -3:-1] == value).all())  # trigger stamped
        c.trainer = TriggerProbe(1, value)

        model = torch.zeros(4)
        base, _ = c.blobs.put(vector_to_bytes(model))
        r = await open_round(c, cohort=("c0",))
        c.track = srv.RoundTrack(r.round_id, time.monotonic())
        req = submit(c, "c0", sha=hashlib.sha256(b"u").hexdigest())
        c.blobs.d[req.update_hash] = vector_to_bytes(torch.ones(4))
        assert (await c._submit(req)).ack.status == pb.ACCEPTED
        await c._close_round(r, model, base, T=0.0, allow_extension=False)
        row = c.run.rows[-1]
        assert row["outcome"] == "commit" and row["asr"] == 1.0 and row["test_acc"] == 0.0
        rlog.close()

    asyncio.run(go())


def test_no_asr_set_without_a_backdoor(tmp_path):
    rlog = LocalLog(tmp_path)
    c = make_coord(rlog, ["attack.name=sign_flip", "attack.fraction=0.4"])
    c.x_test, c.y_test = torch.zeros(4, 1, 8, 8), torch.arange(4)
    assert c._asr_set() is None
    rlog.close()
