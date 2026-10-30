"""Leader side of secure aggregation in deployment mode (mixed into Coordinator).

Per round, with the cohort split into groups:

  KEYS        collect AdvertiseKeys; send each group its KeyRoster (U1 public keys);
              collect ShareKeys (encrypted shares, relayed but unreadable here);
              commit KeysCommitted(group, U2, roster blob) for every group, and only then
              deliver each member the ciphertexts from U2 senders. Every member therefore
              masks against exactly the committed U2.
  COLLECTING  masked inputs arrive as ordinary SubmitUpdate calls (masked=True).
  SURVIVORS   at the deadline commit SurvivorsCommitted(group, S, D) for every group.
  UNMASKING   only now send UnmaskRequest(S, D); rebuild each group's sum from >= t
              responses. Everything unmasking needs (roster, U2, S, D, masked inputs) is
              read back from the log and the blob store, so a new leader runs this same
              code after a takeover and can only ask for the shares the committed sets allow.

The group sums (sum of w_k * delta_k, with sum of w_k as the last coordinate) go to the
aggregator as WeightedInput(is_sum=True), so robust aggregation across groups (WS3) needs
no change here.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import time

import numpy as np
import torch

from dfl.common.seeds import rng
from dfl.common.serialize import bytes_to_vector
from dfl.coordinator.state import RoundState
from dfl.interfaces import WeightedInput
from dfl.proto import fl_pb2 as pb
from dfl.secagg.protocol import SecAggAbort, SecAggServer, dequantize


def make_groups(cohort: list[str], group_size: int, threshold_frac: float, r: np.random.Generator):
    """Random partition into groups of about `group_size` (0: one group). Threshold per group
    t = ceil(frac * size), at least 2 and at most the size."""
    members = list(cohort)
    r.shuffle(members)
    if group_size <= 0 or group_size >= len(members):
        parts = [members]
    else:
        n_groups = max(1, len(members) // group_size)
        parts = [members[i::n_groups] for i in range(n_groups)]
    out = []
    for gid, part in enumerate(parts):
        t = min(len(part), max(2, math.ceil(threshold_frac * len(part))))
        out.append(pb.Group(group_id=gid, members=sorted(part), threshold=t))
    return out


class SecAggLeaderMixin:
    # ------------------------------------------------------------------ per-round scratch
    def _sa_reset(self, round_id: int) -> None:
        self.sa_round = round_id
        self.sa_keys: dict[int, dict[str, tuple[bytes, bytes]]] = {}
        self.sa_mail: dict[int, dict[str, dict[str, bytes]]] = {}   # group -> to -> from -> ct
        self.sa_senders: dict[int, set[str]] = {}
        self.sa_resp: dict[int, dict[str, tuple[dict, dict]]] = {}
        self.sa_event = asyncio.Event()

    def _sa_round_ok(self, fence: pb.Fence, phase_ok) -> RoundState | None:
        r = self.sm.open_round()
        if not self.rlog.is_leader or fence.term < self.rlog.term or r is None \
                or r.round_id != fence.round_id or not r.secagg or not phase_ok(r) \
                or getattr(self, "sa_round", None) != r.round_id:
            return None
        return r

    # ------------------------------------------------------------------ RPCs
    async def AdvertiseKeys(self, request, context):  # noqa: N802
        r = self._sa_round_ok(request.fence, lambda r: r.phase.value == "keys")
        if r is None:
            return pb.Ack(status=pb.REJECTED_LATE, leader_hint=self.rlog.leader_hint)
        gid = r.group_of(request.client_id)
        if gid is None:
            return pb.Ack(status=pb.REJECTED_NOT_IN_COHORT)
        self.sa_keys.setdefault(gid, {})[request.client_id] = (request.c_pk, request.s_pk)
        self.sa_event.set()
        return pb.Ack(status=pb.ACCEPTED)

    async def ShareKeys(self, request, context):  # noqa: N802
        r = self._sa_round_ok(request.fence, lambda r: r.phase.value == "keys")
        if r is None:
            return pb.Ack(status=pb.REJECTED_LATE, leader_hint=self.rlog.leader_hint)
        gid = r.group_of(request.client_id)
        if gid is None or request.client_id not in self.sa_keys.get(gid, {}):
            return pb.Ack(status=pb.REJECTED_NOT_IN_COHORT)
        box = self.sa_mail.setdefault(gid, {})
        for s in request.shares:
            if s.from_client == request.client_id:
                box.setdefault(s.to_client, {})[s.from_client] = s.ciphertext
        self.sa_senders.setdefault(gid, set()).add(request.client_id)
        self.sa_event.set()
        return pb.Ack(status=pb.ACCEPTED)

    async def Unmask(self, request, context):  # noqa: N802
        r = self.sm.rounds.get(request.fence.round_id)
        phase_ok = r is not None and r.phase.value in ("survivors_committed", "aggregated")
        if not self.rlog.is_leader or r is None or not r.secagg or not phase_ok:
            return pb.Ack(status=pb.REJECTED_LATE, leader_hint=self.rlog.leader_hint)
        gid = r.group_of(request.client_id)
        if gid is None or request.client_id not in (r.groups[gid]["survivors"] or []):
            return pb.Ack(status=pb.REJECTED_NOT_IN_COHORT)
        b = {s.owner: s.share for s in request.self_mask_shares}
        k = {s.owner: s.share for s in request.key_shares}
        self.sa_resp.setdefault(gid, {})[request.client_id] = (b, k)
        self.sa_event.set()
        return pb.Ack(status=pb.ACCEPTED)

    # ------------------------------------------------------------------ helpers
    def _sa_params(self, r: RoundState, gid: int) -> pb.SecAggParams:
        g = r.groups[gid]
        return pb.SecAggParams(threshold=g["threshold"], group_id=gid, group_members=g["members"],
                               scale_bits=int(self.cfg["secagg"]["scale_bits"]), modulus_bits=32)

    async def _sa_wait(self, done, timeout_s: float) -> None:
        end = time.monotonic() + timeout_s
        while not done() and time.monotonic() < end:
            self.sa_event.clear()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.sa_event.wait(), max(0.0, end - time.monotonic()))

    # ------------------------------------------------------------------ KEYS
    async def _secagg_keys(self, r: RoundState) -> bool:
        """Rounds 0 and 1. Returns False if no group can reach its threshold (round aborts)."""
        sc = self.cfg["secagg"]
        timeout = float(sc["keys_timeout_s"])
        groups = r.groups

        def all_keys():
            return all(len(self.sa_keys.get(g, {})) == len(x["members"]) for g, x in groups.items())

        await self._sa_wait(all_keys, timeout)
        live = {}
        for gid, g in groups.items():
            roster = self.sa_keys.get(gid, {})
            if len(roster) >= g["threshold"]:
                live[gid] = roster
                ev = pb.CoordinatorEvent(key_roster=pb.KeyRoster(
                    fence=self._fence(r.round_id), group_id=gid,
                    keys=[pb.PublicKeys(client_id=c, c_pk=k[0], s_pk=k[1])
                          for c, k in sorted(roster.items())]))
                self._send(list(roster), ev)
        self._failpoint("keys", r.round_id)

        def all_shares():
            return all(self.sa_senders.get(g, set()) >= set(ro) for g, ro in live.items())

        await self._sa_wait(all_shares, timeout)
        any_live = False
        for gid, g in groups.items():
            roster = live.get(gid, {})
            u2 = sorted(self.sa_senders.get(gid, set()) & set(roster))
            if len(u2) < g["threshold"]:
                u2 = []  # group cannot complete; commit an empty U2 so the round can move on
            blob = json.dumps({c: [k[0].hex(), k[1].hex()] for c, k in sorted(roster.items())},
                              sort_keys=True).encode()
            roster_hash, _ = await asyncio.to_thread(self.blobs.put, blob, "secagg_roster")
            await self._propose(keys=pb.KeysCommitted(round_id=r.round_id, group_id=gid, key_holders=u2,
                                                      roster_hash=roster_hash))
            if not u2:
                continue
            any_live = True
            box = self.sa_mail.get(gid, {})
            for to in u2:
                shares = [pb.EncryptedShare(from_client=f, to_client=to, ciphertext=ct)
                          for f, ct in sorted(box.get(to, {}).items()) if f in u2 and f != to]
                self._send([to], pb.CoordinatorEvent(share_bundle=pb.ShareBundle(
                    fence=self._fence(r.round_id), shares=shares)))
        return any_live

    # ------------------------------------------------------------------ SURVIVORS + UNMASKING
    async def _secagg_survivors(self, r: RoundState) -> None:
        """Fix S and D in the log for every group. Called with collection closed."""
        for gid, g in sorted(r.groups.items()):
            if g["survivors"] is not None:
                continue  # committed by a previous leader
            holders = set(g["key_holders"] or [])
            S = sorted(holders & set(r.accepted))
            D = sorted(holders - set(S))
            await self._propose(survivors=pb.SurvivorsCommitted(round_id=r.round_id, group_id=gid,
                                                                survivors=S, dropouts=D))

    async def _secagg_unmask(self, r: RoundState) -> list[WeightedInput]:
        """Round 3, from committed state only. Returns one is_sum input per group that unmasked."""
        # C9: unmasking only after every group's survivor set is in the log.
        assert r.phase.value in ("survivors_committed", "aggregated"), "unmask before survivors committed"
        if getattr(self, "sa_round", None) != r.round_id:
            self._sa_reset(r.round_id)  # takeover: a fresh leader
        self.sa_resp = {}
        live = {gid: g for gid, g in r.groups.items() if len(g["survivors"] or []) >= g["threshold"]}
        for gid, g in live.items():
            ev = pb.CoordinatorEvent(unmask_request=pb.UnmaskRequest(
                fence=self._fence(r.round_id), survivors=g["survivors"], dropouts=g["dropouts"]))
            self._send(g["survivors"], ev)
            self._event("unmask_request_sent", round_id=r.round_id, group=gid,
                        applied_index=self.sm.applied_index)
        self._failpoint("unmasking", r.round_id)

        def enough():
            return all(len(self.sa_resp.get(gid, {})) >= len(g["survivors"]) for gid, g in live.items())

        await self._sa_wait(enough, float(self.cfg["secagg"]["unmask_timeout_s"]))
        out = []
        scale = int(self.cfg["secagg"]["scale_bits"])
        for gid, g in sorted(live.items()):
            responses = self.sa_resp.get(gid, {})
            if len(responses) < g["threshold"]:
                self._event("group_failed", round_id=r.round_id, group=gid, responses=len(responses))
                continue
            roster_raw = json.loads(await asyncio.to_thread(self.blobs.get, g["roster_hash"]))
            srv = SecAggServer(r.round_id, gid, g["threshold"])
            srv.roster = {c: (bytes.fromhex(k[0]), bytes.fromhex(k[1])) for c, k in roster_raw.items()}
            srv.u2 = list(g["key_holders"])
            for c in g["survivors"]:
                blob = await asyncio.to_thread(self.blobs.get, r.accepted[c].update_hash)
                srv.inputs[c] = bytes_to_vector(blob).numpy().view(np.uint32)
            try:
                total = srv.unmask(g["survivors"], g["dropouts"], responses)
            except (SecAggAbort, ValueError) as e:
                self._event("group_failed", round_id=r.round_id, group=gid, error=str(e))
                continue
            vec = dequantize(total, scale)
            out.append(WeightedInput(f"g{gid:03d}", torch.from_numpy(vec[:-1]).to(torch.float32),
                                     float(vec[-1]), is_sum=True))
        return out


def secagg_groups_for(cfg: dict, cohort: list[str], seed: int, round_id: int):
    sc = cfg["secagg"]
    return make_groups(cohort, int(sc["group_size"]), float(sc["threshold_frac"]),
                       rng(seed, "groups", round_id))
