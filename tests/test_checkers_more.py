"""Checkers C3 (bit-exact aggregate and new model) and C4 (replica model hashes agree) on real,
synthetic run directories: Raft logs on disk, blobs in a BlobStore, config and meta files.
Untampered runs pass; each tamper (flipped blob byte, wrong new model, wrong aggregate, a replica
that committed a different model) must be flagged. Tiny vectors, no deployment."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
import yaml

pytest.importorskip("dfl.proto.fl_pb2", reason="run scripts/gen_proto.py first")

from dfl.blobstore.store import BlobCorrupted, BlobStore  # noqa: E402
from dfl.checkers import post  # noqa: E402
from dfl.common.serialize import vector_to_bytes  # noqa: E402
from dfl.coordinator.state import Accepted, accepted_set_hash  # noqa: E402
from dfl.interfaces import RoundContext, WeightedInput  # noqa: E402
from dfl.plugins.aggregators import build_aggregator  # noqa: E402
from dfl.proto import fl_pb2 as pb  # noqa: E402
from dfl.raft.core import Entry  # noqa: E402
from dfl.raft.storage import FileStorage  # noqa: E402

AGG_CFG = {"aggregator": "fedavg", "fixed_point_bits": 24, "server_lr": 1.0}
CLIENTS = ("c0", "c1", "c2")
WEIGHTS = {"c0": 10.0, "c1": 20.0, "c2": 30.0}
REPLICAS = ("r0", "r1", "r2")


def _cmd(**kw) -> bytes:
    return pb.RoundCommand(**kw).SerializeToString()


def _vec(seed: int, n: int = 16) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, generator=g)


class Run:
    """A one-round run directory. `entries` is the list of (term, command bytes) every replica holds."""

    def __init__(self, root: Path, lr: float = 1.0, secagg: bool = False):
        self.dir = root / "run"
        self.blobs = BlobStore(root / "run" / "blobs" / "b1")
        self.lr, self.secagg = lr, secagg
        self.base = _vec(0)
        self.updates = {c: _vec(i + 1) for i, c in enumerate(CLIENTS)}
        cfg = {"aggregation": {**AGG_CFG, "server_lr": lr}, "seed": 7,
               "round": {"min_participants": 3}, "deploy": {"state_dir": str(root / "gone")}}
        agg = build_aggregator(cfg["aggregation"])
        inputs = [WeightedInput(c, self.updates[c], WEIGHTS[c]) for c in CLIENTS]
        self.result = agg.aggregate(inputs, RoundContext(0, 7, self.base, cfg))
        self.new = self.base + lr * self.result
        self.cfg = cfg
        self.sha_base = self._put(self.base)
        self.sha_upd = {c: self._put(u) for c, u in self.updates.items()}
        self.sha_res = self._put(self.result)
        self.sha_new = self._put(self.new)

    def _put(self, v: torch.Tensor) -> str:
        return self.blobs.put(vector_to_bytes(v))

    def entries(self, model_hash: str | None = None, result_hash: str | None = None,
                chaos: bool = False) -> list[tuple[int, bytes]]:
        out: list[tuple[int, bytes]] = [(1, b"")]  # the leader's no-op
        groups = [pb.Group(group_id=0, members=list(CLIENTS), threshold=2)] if self.secagg else []
        out.append((1, _cmd(open=pb.OpenRound(round_id=0, base_model_hash=self.sha_base, cohort=list(CLIENTS),
                                              deadline_unix_ms=10**13, secagg=self.secagg, groups=groups))))
        if self.secagg:
            out.append((1, _cmd(keys=pb.KeysCommitted(round_id=0, group_id=0, key_holders=list(CLIENTS),
                                                      roster_hash="f" * 64))))
        if chaos:
            out.append((1, _cmd(chaos=pb.ChaosMark(round_id=0, point="collecting", node="r0"))))
        for c in CLIENTS:
            out.append((1, _cmd(accept=pb.UpdateAccepted(round_id=0, client_id=c, update_hash=self.sha_upd[c],
                                                         n_samples=int(WEIGHTS[c]), weight=WEIGHTS[c]))))
        if self.secagg:
            out.append((1, _cmd(survivors=pb.SurvivorsCommitted(round_id=0, group_id=0, survivors=list(CLIENTS),
                                                                dropouts=[]))))
        digest = accepted_set_hash(0, {c: Accepted(self.sha_upd[c], int(WEIGHTS[c]), WEIGHTS[c]) for c in CLIENTS})
        out.append((1, _cmd(aggregated=pb.Aggregated(round_id=0, result_hash=result_hash or self.sha_res,
                                                     accepted_set_hash=digest))))
        out.append((1, _cmd(committed=pb.Committed(round_id=0, model_hash=model_hash or self.sha_new,
                                                   accepted_count=len(CLIENTS)))))
        return out

    def write_replicas(self, per_replica: dict[str, list[tuple[int, bytes]]]) -> None:
        (self.dir / "config.yaml").write_text(yaml.safe_dump(self.cfg))
        for node, entries in per_replica.items():
            st = FileStorage(self.dir / "state" / node / "raft")
            st.truncate_and_append(1, [Entry(t, c) for t, c in entries])
            st.close()

    def view(self) -> post.RunView:
        return post.RunView(self.dir)

    def blob_path(self, sha: str) -> Path:
        return self.blobs.root / sha[:2] / sha


def make_run(tmp_path: Path, **kw) -> Run:
    chaos = kw.pop("chaos", False)
    run = Run(tmp_path, **kw)
    run.dir.mkdir(parents=True, exist_ok=True)
    run.write_replicas({n: run.entries(chaos=chaos) for n in REPLICAS})
    return run


# ---------------------------------------------------------------- baseline
def test_untampered_run_passes_every_log_based_check(tmp_path):
    v = make_run(tmp_path).view()
    res = post.check_run(v)
    assert res["C3"][0] == post.PASS and "1 committed" in res["C3"][1]
    assert res["C4"][0] == post.PASS
    assert res["C2"][0] == post.PASS and res["C6"][0] == post.PASS
    assert not [k for k, (s, _) in res.items() if s == post.FAIL]


def test_chaos_mark_in_log_does_not_disturb_checks(tmp_path):
    v = make_run(tmp_path, chaos=True).view()
    assert v.sm.rounds[0].phase == "committed"
    assert post.c3(v)[0] == post.PASS and post.c4(v)[0] == post.PASS


@pytest.mark.parametrize("lr", [0.5, 1.0, 0.1])
def test_c3_new_model_is_base_plus_lr_times_aggregate(tmp_path, lr):
    run = make_run(tmp_path, lr=lr)
    assert torch.equal(run.new, run.base + lr * run.result)
    status, detail = post.c3(run.view())
    assert status == post.PASS, detail


def test_c3_uses_the_configured_server_lr(tmp_path):
    run = make_run(tmp_path, lr=0.5)
    run.cfg["aggregation"]["server_lr"] = 1.0  # config now disagrees with what the leader applied
    (run.dir / "config.yaml").write_text(yaml.safe_dump(run.cfg))
    assert post.c3(run.view())[0] == post.FAIL


# ---------------------------------------------------------------- C3 tampering
def test_c3_flags_flipped_byte_in_committed_model_blob(tmp_path):
    run = make_run(tmp_path)
    p = run.blob_path(run.sha_new)
    raw = bytearray(p.read_bytes())
    raw[-1] ^= 0x01  # last byte lies in the tensor data
    p.write_bytes(bytes(raw))
    with pytest.raises(BlobCorrupted):
        post.c3(run.view())
    res = post.check_run(run.view())  # the driver reports a checker crash as a failure, not a pass
    assert res["C3"][0] == post.FAIL and "BlobCorrupted" in res["C3"][1]


def test_c3_flags_new_model_that_is_not_base_plus_aggregate(tmp_path):
    run = make_run(tmp_path)
    off = run.new.clone()
    off[3] += 1e-6  # a different, perfectly well-formed model, correctly content-addressed
    bad = run._put(off)
    assert bad != run.sha_new
    run.write_replicas({n: run.entries(model_hash=bad) for n in REPLICAS})
    status, detail = post.c3(run.view())
    assert status == post.FAIL and "new model != base" in detail


def test_c3_flags_single_ulp_difference(tmp_path):
    run = make_run(tmp_path)
    off = run.new.clone()
    off[0] = torch.nextafter(off[0], torch.tensor(float("inf")))
    run.write_replicas({n: run.entries(model_hash=run._put(off)) for n in REPLICAS})
    assert post.c3(run.view())[0] == post.FAIL  # bit-exact, not allclose


def test_c3_flags_aggregate_not_recomputable_from_logged_updates(tmp_path):
    run = make_run(tmp_path)
    wrong = run.result.clone()
    wrong[5] += 1e-3
    sha_wrong = run._put(wrong)
    sha_new = run._put(run.base + run.lr * wrong)  # new = base + lr*logged aggregate: first test passes
    run.write_replicas({n: run.entries(model_hash=sha_new, result_hash=sha_wrong) for n in REPLICAS})
    status, detail = post.c3(run.view())
    assert status == post.FAIL and "recomputed aggregate differs" in detail


def test_c3_flags_a_swapped_update_blob(tmp_path):
    run = make_run(tmp_path)
    swapped = {**run.sha_upd, "c1": run._put(_vec(99))}  # logged hash points at another vector
    entries = []
    for t, c in run.entries():
        m = pb.RoundCommand.FromString(c) if c else None
        if m is not None and m.WhichOneof("cmd") == "accept" and m.accept.client_id == "c1":
            m.accept.update_hash = swapped["c1"]
            c = m.SerializeToString()
        entries.append((t, c))
    # accepted_set_hash in the Aggregated entry no longer matches: the state machine refuses to
    # aggregate, so the round never commits and C3 has nothing to verify (and cannot be fooled).
    run.write_replicas({n: entries for n in REPLICAS})
    v = run.view()
    assert v.sm.rounds[0].phase != "committed"
    assert post.c3(v)[0] == post.PASS and "0 committed" in post.c3(v)[1]


def test_c3_missing_blobs_are_n_a_not_pass(tmp_path):
    run = make_run(tmp_path)
    run.blob_path(run.sha_res).unlink()
    assert post.c3(run.view())[0] == post.NA


def test_c3_secagg_round_checks_new_model_but_cannot_recompute(tmp_path):
    run = make_run(tmp_path, secagg=True)
    assert post.c3(run.view())[0] == post.PASS
    bad = run._put(run.new + 1e-3)
    run.write_replicas({n: run.entries(model_hash=bad) for n in REPLICAS})
    assert post.c3(run.view())[0] == post.FAIL
    # the aggregate of a masked round cannot be recomputed from the (masked) update blobs, so a
    # wrong-but-consistent aggregate is accepted by C3; C8 is where that is enforced.
    wrong = run.result + 1e-3
    run.write_replicas({n: run.entries(model_hash=run._put(run.base + wrong), result_hash=run._put(wrong))
                        for n in REPLICAS})
    assert post.c3(run.view())[0] == post.PASS


# ---------------------------------------------------------------- C4
def test_c4_all_replicas_agree(tmp_path):
    status, detail = post.c4(make_run(tmp_path).view())
    assert status == post.PASS and "3 replicas" in detail


def test_c4_single_replica_is_n_a(tmp_path):
    run = Run(tmp_path)
    run.dir.mkdir(parents=True, exist_ok=True)
    run.write_replicas({"coord-1": run.entries()})
    assert post.c4(run.view())[0] == post.NA


def test_c4_flags_replica_that_committed_a_different_model(tmp_path):
    run = make_run(tmp_path)
    other = hashlib.sha256(b"a different model").hexdigest()
    per = {n: run.entries() for n in REPLICAS}
    per["r2"] = run.entries(model_hash=other)  # r0 and r1 form the majority; r2 disagrees
    run.write_replicas(per)
    v = run.view()
    assert v.sm.rounds[0].model_hash == run.sha_new  # the majority prefix still decides the committed model
    status, detail = post.c4(v)
    assert status == post.FAIL and "[0]" in detail


def test_c4_flags_corrupted_command_bytes_in_one_replica(tmp_path):
    run = make_run(tmp_path)
    ents = run.entries()
    # flip a byte inside the model-hash string of the Committed entry on one replica
    term, cmd = ents[-1]
    i = cmd.index(run.sha_new.encode()) + 5
    flipped = cmd[:i] + bytes([cmd[i] ^ 0x01]) + cmd[i + 1:]
    assert pb.RoundCommand.FromString(flipped).committed.model_hash != run.sha_new
    per = {n: run.entries() for n in REPLICAS}
    per["r1"] = ents[:-1] + [(term, flipped)]
    run.write_replicas(per)
    assert post.c4(run.view())[0] == post.FAIL


def test_c4_tolerates_a_lagging_replica(tmp_path):
    run = make_run(tmp_path)
    per = {n: run.entries() for n in REPLICAS}
    per["r2"] = per["r2"][:3]  # r2 has not yet received the commit
    run.write_replicas(per)
    status, detail = post.c4(run.view())
    assert status == post.PASS, detail


def test_c4_ignores_uncommitted_tail_on_a_dead_leader(tmp_path):
    """An entry only one replica holds never committed; its divergence is not a C4 violation."""
    run = make_run(tmp_path)
    per = {n: run.entries() for n in REPLICAS}
    per["r0"] = per["r0"] + [(2, _cmd(committed=pb.Committed(round_id=5, model_hash="9" * 64,
                                                             accepted_count=3)))]
    run.write_replicas(per)
    v = run.view()
    assert len(v.committed) == len(run.entries())
    assert post.c4(v)[0] == post.PASS


def test_main_exit_code_reflects_tampering(tmp_path, capsys):
    run = make_run(tmp_path)
    assert post.main([str(run.dir)]) == 0
    per = {n: run.entries() for n in REPLICAS}
    per["r2"] = run.entries(model_hash="e" * 64)
    run.write_replicas(per)
    assert post.main([str(run.dir)]) == 1
    out = json.loads((run.dir / "checks.json").read_text())
    assert out["C4"][0] == post.FAIL
    assert "C4" in capsys.readouterr().out


# ---------------------------------------------------------------- C3, async FedBuff
def _async_view(stale_scaled: bool, async_enabled: bool):
    """Two committed rounds; round 1 holds one fresh update and one trained on round 0's base model
    (tau = 1), which the leader scales by s(1) = 2^-0.5 before the weighted mean."""
    from types import SimpleNamespace

    from dfl.coordinator.state import Phase, RoundState
    from dfl.workloads import staleness_scale

    cfg = {"aggregation": AGG_CFG, "seed": 7, "async": {"enabled": async_enabled, "staleness_exponent": 0.5}}
    agg = build_aggregator(AGG_CFG)
    store: dict[str, torch.Tensor] = {}

    def put(v: torch.Tensor) -> str:
        h = hashlib.sha256(vector_to_bytes(v)).hexdigest()
        store[h] = v
        return h

    base0, u0 = _vec(0), _vec(1)
    res0 = agg.aggregate([WeightedInput("c0", u0, 1.0)], RoundContext(0, 7, base0, cfg))
    base1 = base0 + res0
    fresh, stale = _vec(2), _vec(3)
    scaled = stale * staleness_scale(1, 0.5) if stale_scaled else stale
    res1 = agg.aggregate([WeightedInput("c0", fresh, 1.0), WeightedInput("c1", scaled, 1.0)],
                         RoundContext(1, 7, base1, cfg))
    rounds = {
        0: RoundState(0, put(base0), ["c0"], 0, "", False, Phase.COMMITTED,
                      accepted={"c0": Accepted(put(u0), 1, 1.0)}, result_hash=put(res0), model_hash=put(base1)),
        1: RoundState(1, put(base1), ["c0", "c1"], 0, "", False, Phase.COMMITTED,
                      accepted={"c0": Accepted(put(fresh), 1, 1.0, base_round=1),
                                "c1": Accepted(put(stale), 1, 1.0, base_round=0)},
                      result_hash=put(res1), model_hash=put(base1 + res1)),
    }
    return SimpleNamespace(cfg=cfg, sm=SimpleNamespace(rounds=rounds),
                           blob=lambda h: vector_to_bytes(store[h]) if h in store else None)


def test_c3_recomputes_async_rounds_with_the_staleness_discount():
    status, detail = post.c3(_async_view(stale_scaled=True, async_enabled=True))
    assert status == post.PASS and "2 committed rounds" in detail, detail


def test_c3_flags_an_async_round_that_skipped_the_staleness_discount():
    status, detail = post.c3(_async_view(stale_scaled=False, async_enabled=True))
    assert status == post.FAIL and "round 1" in detail
