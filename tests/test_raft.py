"""Raft core under the randomized harness, plus mutation tests: each planted bug is a
classic Raft mistake, and the harness must catch it. A harness that never fails proves
nothing; these show it can."""

import pytest

from dfl.raft import core
from dfl.raft.core import AppendReply, RaftCore, Role, VoteReply
from dfl.raft.sim import SimConfig, Violation, run_seed


# Kept small so the suite stays fast; the gate is `python -m dfl.raft.sim --seeds 10000`.
def test_harness_passes_on_correct_core():
    for seed in range(60):
        run_seed(seed)


def test_five_node_cluster():
    for seed in range(15):
        run_seed(seed, SimConfig(nodes=5))


def test_single_node_commits_alone():
    n = RaftCore("n0", ["n0"], core.Storage(), __import__("random").Random(0))
    n.tick(0)
    n.tick(1000)
    assert n.role == Role.LEADER
    idx = n.propose(b"x")
    assert n.commit_index == idx
    assert [e.command for _, e in n.take_committed()] == [b"", b"x"]


# ---------------------------------------------------------------- planted bugs
def _vote_twice(self, now, src, m):
    """Bug: ignores votedFor, so a node can vote for two candidates in one term."""
    up = (m.last_log_term, m.last_log_index) >= (self.last_term, self.last_index)
    grant = m.term == self.term and up
    if grant:
        self.storage.set_term_vote(self.term, m.candidate)
        self._reset_election_timer(now)
    self._out.append((src, VoteReply(self.term, grant)))


def _vote_stale_log(self, now, src, m):
    """Bug: skips the up-to-date check, so a candidate missing committed entries can win."""
    grant = m.term == self.term and self.storage.voted_for in (None, m.candidate)
    if grant:
        self.storage.set_term_vote(self.term, m.candidate)
        self._reset_election_timer(now)
    self._out.append((src, VoteReply(self.term, grant)))


def _commit_old_terms(self):
    """Bug (Figure 8): commits entries from earlier terms by counting replicas."""
    for n in range(self.last_index, self.commit_index, -1):
        replicas = 1 + sum(1 for p in self.peers if self.match_index.get(p, 0) >= n)
        if replicas >= self.quorum():
            self.commit_index = n
            return


_orig_on_append = RaftCore._on_append


def _follower_commits_unverified(self, now, src, m):
    """Bug: follower advances commitIndex to leaderCommit even past what it verified."""
    _orig_on_append(self, now, src, m)
    if self._out and isinstance(self._out[-1][1], AppendReply) and self._out[-1][1].success:
        self.commit_index = max(self.commit_index, min(m.leader_commit, self.last_index))


def _always_truncate(self, now, src, m):
    """Bug: truncates the log after prevIndex on every AppendEntries, so a stale, reordered
    request can delete entries that were already committed."""
    if m.term >= self.term and m.prev_index <= self.last_index \
            and self.term_at(m.prev_index) == m.prev_term:
        del self.storage.log[m.prev_index:]
    _orig_on_append(self, now, src, m)


MUTANTS = {
    "vote_twice": ("_on_request_vote", _vote_twice),
    "vote_stale_log": ("_on_request_vote", _vote_stale_log),
    "commit_old_terms": ("_advance_commit", _commit_old_terms),
    "follower_commits_unverified": ("_on_append", _follower_commits_unverified),
    "always_truncate": ("_on_append", _always_truncate),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_harness_catches_planted_bug(name, monkeypatch):
    # Measured first detections: seed 0-1 for the vote and truncation bugs, about 100-175
    # for the two commit-rule bugs. 1000 seeds leaves a wide margin.
    attr, fn = MUTANTS[name]
    monkeypatch.setattr(RaftCore, attr, fn)
    for seed in range(1000):
        try:
            run_seed(seed)
        except Violation:
            return
    pytest.fail(f"harness did not catch {name} in 1000 seeds")
