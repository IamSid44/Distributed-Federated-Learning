# 02. Raft and the round state machine

Chapter [01](01-foundations.md) said: to survive coordinator crashes, replicate a deterministic state machine and make all replicas agree on one log. This chapter explains **Raft** (Ongaro and Ousterhout 2014), the algorithm that provides the agreement, then how this repository builds the round lifecycle on top of it, how a new leader takes over a round in flight, and how the Raft code is tortured in a simulator.

## 2.1 What Raft guarantees

Three coordinator replicas each keep a log of commands. We want:

- **Agreement**: all replicas end with the same log, in the same order.
- **Durability**: a command reported as committed survives any minority of crashes.
- **Availability**: while a majority is up and connected, new commands are accepted.

Raft does it by electing one **leader** that alone accepts and orders commands, replicating its log to the **followers**, and declaring an entry **committed** once a majority stores it.

## 2.2 Roles, terms and elections

```mermaid
stateDiagram-v2
    [*] --> Follower
    Follower --> Candidate: election timeout, no leader heard
    Candidate --> Leader: votes from a majority
    Candidate --> Candidate: timeout again, new term
    Candidate --> Follower: sees a higher term or a current leader
    Leader --> Follower: sees a higher term, or CheckQuorum fails
```

Time is cut into **terms** 1, 2, 3, ... Each term has at most one leader. Every message carries the sender's term; a node that sees a higher term adopts it and becomes a follower, and a message with a lower term is rejected. Terms are the fencing tokens of chapter 01.

A follower that hears no leader within its **election timeout** (random, 1000 to 2000 ms in deployment) becomes a **candidate**: it increments its term, votes for itself and sends `RequestVote(term, last_log_index, last_log_term)`. A node grants its vote only if it has not voted for someone else in this term (the vote is persisted) and the candidate's log is **at least as up to date** as its own (compare `(last_log_term, last_log_index)`). A majority of votes makes a leader, which immediately appends a **no-op** entry in its new term. Randomized timeouts make repeated split votes unlikely.

Worked example. A leads term 1 and crashes. B's timer fires first: B moves to term 2, votes for itself and asks A and C. A is down; C has not voted in term 2 and B's log is as long as C's, so C grants. Two of three votes: B leads term 2 and appends a no-op. If A comes back it sees term 2 in B's heartbeat, steps down and catches up. In E5 this takes about 1.1 to 1.7 s, dominated by the configured timeout.

Why the up-to-date rule: a committed entry lives on a majority, a winner needs a majority of votes, and the two majorities share a node that has the entry and will refuse a candidate whose log lacks it. So every new leader holds every committed entry.

## 2.3 Log replication and the commit rule

The leader sends `AppendEntries(term, prev_log_index, prev_log_term, entries, leader_commit)`. A follower accepts only if its log has an entry at `prev_log_index` with term `prev_log_term` (the **consistency check**); otherwise the leader backs up and retries, which repairs any divergence. Because the check is inductive, an accepted append means the follower's log equals the leader's up to that point.

The **commit index** is the highest index `n` such that a majority has stored `n` **and the entry at `n` is from the leader's current term** ([core.py `_advance_commit`](../dfl/raft/core.py)). Followers learn it from `leader_commit` in later appends (heartbeats included) and apply entries in order.

Worked example. Leader log `1:1 2:1 3:2` (index:term), follower B has all three, follower C has `1:1 2:1`. Index 3 is on 2 of 3 nodes and its term is the current term 2, so commit index = 3.

**Why only current-term entries count.** An old-term entry that happens to sit on a majority can still be overwritten by a later leader that never saw it (the paper's "Figure 8" scenario). So a leader never commits old-term entries by counting; they commit indirectly when an entry of its own term commits. That is the job of the no-op appended at election.

**Durability.** Term, vote and log are fsynced before a node replies ([storage.py](../dfl/raft/storage.py)); the metadata file is replaced by write-temp, fsync, rename, and the **directory** is fsynced after the rename so the rename itself survives a crash. A torn last log entry is repaired on restart.

## 2.4 The five safety properties

| Property | Statement |
|---|---|
| Election Safety | at most one leader per term |
| Leader Append-Only | a leader never overwrites or deletes its own entries |
| Log Matching | same index and term on two logs means identical prefixes |
| Leader Completeness | a committed entry is in the log of every later leader |
| State Machine Safety | no two servers apply different entries at the same index |

State Machine Safety is what the application relies on: every replica runs the same commands in the same order.

## 2.5 Two liveness guards: CheckQuorum and the vote-disruption rule

Plain Raft is safe but has two liveness problems that the chaos runs hit (both ported from the `deploy-mode` branch into [core.py](../dfl/raft/core.py)):

- **CheckQuorum.** A leader cut off from the majority keeps believing it leads and keeps answering clients it can no longer commit for. Now a leader that has not heard from a majority within one election timeout steps down (same term).
- **Vote-disruption guard (Raft paper section 6).** A node isolated by a partition keeps timing out and raising its term. When it reconnects, its high-term `RequestVote` would depose a perfectly healthy leader. Now a node ignores a `RequestVote` while it is the leader or has heard from a live leader within the minimum election timeout.

Worked example. Replicas r0 (leader, term 5), r1, r2. A partition isolates r2 for 10 s; r2 keeps timing out and reaches term 9. When the partition heals, r2 asks r0 and r1 for votes at term 9. Without the guard, r1 would adopt term 9, forget r0 as its leader, and the round in progress would stall for an election that r2 (with a stale log) cannot even win. With the guard, r1 (heard from r0 milliseconds ago) and r0 (the leader) simply ignore the request. The guard narrows the disruption rather than removing it: r0 can still learn term 9 from r2's reply to a heartbeat and step down; pre-vote would close that gap and is out of scope. Both guards are on by default (`check_quorum: true`); the simulator runs half of its seeds with them off (section 2.11).

**Scope.** Fixed membership, no pre-vote (the two guards cover the disruption pre-vote would prevent), and **no snapshots or log compaction** (a run's log holds a handful of entries per round, so even 200 rounds stay small). The writeup's "snapshots" claim was cut.

## 2.6 How the repo layers Raft

```mermaid
flowchart TB
    CO["Coordinator (server.py): drives rounds, serves clients"] --> RL["ReplicatedLog (log.py): propose, wait_ready, term, is_leader"]
    RL --> RAFTLOG["RaftLog (raft/node.py): gRPC, real clock, FileStorage"]
    RL --> LOCAL["LocalLog (log.py): single node"]
    RAFTLOG --> CORE["RaftCore (raft/core.py): pure logic, no sockets, no clock"]
    SIM["Simulator (raft/sim.py)"] --> CORE
    CO --> SM["RoundStateMachine (state.py)"]
```

- [RaftCore](../dfl/raft/core.py) is pure: the caller feeds `tick(now)`, `receive(now, src, msg)`, `propose(cmd)` and collects `take_messages()` and `take_committed()`. The same code runs in the simulator and in production.
- [RaftLog](../dfl/raft/node.py) wraps it with gRPC; a lost RPC is a lost message.
- [ReplicatedLog](../dfl/coordinator/log.py) is what the coordinator sees. **`propose(cmd)` returns only after the entry is committed and applied.** The coordinator never acts on a transition before that; this one rule is what makes failover, idempotency and SecAgg safety work.

### A proposal can fail in three ways

| Exception | Meaning | The coordinator must |
|---|---|---|
| `NotLeader` | leadership lost; the entry did not take effect for us | stop driving; close client streams so clients find the new leader |
| `ProposeTimeout` | no commit within 10 s; **outcome unknown** | re-read the log; a client gets `NOT_LEADER` and resubmits (answered `DUPLICATE` if the first try landed) |
| `CommandRejected` | the entry committed, but `apply` refused it (a logged no-op) | never act as if it worked: a definite rejection for an update, an abort for a round transition (fix B1) |

### The no-op barrier: `wait_ready`

Until a new leader's no-op has committed and been applied, its state machine may lack entries earlier leaders committed. Acting before then (for example asking "which round is open?") uses stale state (bug B3). Now `RaftCore.ready()` is true only when `commit_index ≥ noop_index` and everything committed is applied; the coordinator awaits `wait_ready()` before driving rounds, and answers `NOT_LEADER` to submissions until then.

## 2.7 The round lifecycle as a replicated state machine

[RoundStateMachine](../dfl/coordinator/state.py) holds one record per round plus the open round, the current model hash and the next round id. It changes only through `apply(index, command)`.

```mermaid
stateDiagram-v2
    [*] --> Collecting: OpenRound (plain)
    [*] --> Keys: OpenRound (SecAgg)
    Keys --> Collecting: KeysCommitted for every group
    Collecting --> Collecting: UpdateAccepted, DeadlineExtended
    Collecting --> SurvivorsCommitted: SurvivorsCommitted for every group (SecAgg)
    Collecting --> Aggregated: Aggregated (plain)
    SurvivorsCommitted --> Aggregated: Aggregated
    Aggregated --> Committed: Committed
    Keys --> Aborted
    Collecting --> Aborted
    SurvivorsCommitted --> Aborted
```

The log entries ([fl.proto](../dfl/proto/fl.proto) `RoundCommand`) and the checks `apply` makes, so that safety never depends on the leader behaving:

| Command | Records | `apply` refuses it unless |
|---|---|---|
| `OpenRound` | round id, base model hash, cohort, deadline, config hash, SecAgg groups | no round is open; id is the next one; base is the latest committed model |
| `KeysCommitted` | per group: key holders `U2` | phase `keys` |
| `DeadlineExtended` | a later deadline | phase `keys` or `collecting`; never earlier |
| `UpdateAccepted` | client, update hash, `n_samples`, weight, arrival time, `base_round` (async) | phase `collecting`; client in cohort; **not already accepted**; under SecAgg its group's survivors are not yet fixed |
| `SurvivorsCommitted` | per group: survivors `S`, dropouts `D` | `S` and `D` partition `U2`; never changes once set |
| `Aggregated` | result hash, accepted-set hash | accepted-set hash matches the log; a SecAgg round must already be in `survivors_committed` |
| `Committed` | new model hash, count | phase `aggregated` |
| `Aborted` | reason | the round is open |
| `ChaosMark` | "failpoint (round, point) fired" | not fired before; touches no round state |

A refused command stays in the log as a no-op that every replica refuses identically, so a bad proposal never jams the log.

**Phase names do not match one to one.** The writeup's figure draws seven states (Open, Keys, Collecting, Survivors, Unmasking, Aggregated, Committed); the code has six `Phase` values (`keys`, `collecting`, `survivors_committed`, `aggregated`, `committed`, `aborted`); there are eight failpoints (section 2.9). "Unmasking" is an activity between two logged states, not a state.

## 2.8 The leader's loop and fencing in practice

Every replica runs [server.py `Coordinator.lead`](../dfl/coordinator/server.py); only the Raft leader drives:

```
lead            await wait_ready(), then _drive
_drive          rebuild the adaptive-deadline history from the log (B6), wait for clients to rejoin,
                _resume the open round if there is one, then loop _one_round
_one_round      select cohort, deadline T -> propose OpenRound
                [SecAgg] key exchange -> propose KeysCommitted
                _close_round: collect until T (one extension if < K), snapshot the accepted set
                [SecAgg] propose SurvivorsCommitted, unmask
                aggregate (fixed point, sorted) -> propose Aggregated -> propose Committed
```

Rules that matter:

- A submission is validated before proposing (fence term, blob exists, round open, in cohort, not duplicate, weight correct) and proposed under a lock; `apply` re-validates.
- Closing a round takes the same lock and **snapshots** the accepted set; that snapshot is what gets aggregated (bug B4 was reading the live set).
- If aggregation fails (a NaN or infinite update makes the fixed-point encoder raise), the leader logs `aggregate_failed` and aborts the round instead of crashing; otherwise every future leader would crash on the same bytes.
- The moment Raft steps the leader down, its round driver is **cancelled** and every client stream is closed.

**Clients cooperate with failover** ([client/node.py](../dfl/client/node.py)):

- A client keeps the newest fence `(term, round)` it has seen for each round, even while training. An update rejected as `REJECTED_STALE_TERM` is resubmitted under the newer fence (bug B2).
- A client keeps **every submission of a round that has not committed** and offers it again to a new leader, which answers `DUPLICATE` if the earlier accept survived. (Found by the chaos runs: a leader acknowledged updates, then lost leadership before the accept entries committed; the next leader saw none and aborted.)
- A new leader waits (at most 2 × the dead-client timeout) for the previous round's contributors to rejoin before selecting a cohort, so a fresh leader does not open a round with an empty cohort.
- `RoundAborted` makes a client drop the round entirely: training stops, nothing is resubmitted, SecAgg secrets are forgotten.

## 2.9 Failover: what a new leader does with a round in flight

[`_resume`](../dfl/coordinator/server.py) looks at the open round's logged phase:

| Phase in the log | New leader | Why it is safe |
|---|---|---|
| none open | start the next round | nothing in flight |
| `collecting` | re-announce the round under its own term, collect until the **logged** deadline | accepted updates are in the log; resubmissions get `DUPLICATE` or `ACCEPTED` |
| `survivors_committed` (SecAgg) | unmask with exactly the logged `S` and `D` | clients refuse any request that would reveal the other share type (chapter [03](03-privacy-and-robustness.md)) |
| `aggregated` | commit `base + server_lr × logged aggregate`; the **logged blob is authoritative**. A plain round also recomputes it as a check (`recompute_mismatch` event if different) | the log already says what the aggregate is; bug B5 was crash-looping on a mismatch |
| `keys` (SecAgg) | **abort** and reopen under a new id | key-exchange state lived only in the dead leader's memory; nothing was unmasked yet |

The `keys` abort is by design; re-keying on takeover was never built. It is also why the SecAgg `after_open` and `keys` failpoints end with a different final model than the no-fault run (the round ids, which seed training, shift).

## 2.10 Failpoints: crashing at an exact point

A **failpoint** kills the leader at one exact point of one exact round, for E5. Config `chaos.failpoints: [{round: 2, point: keys}]`. On reaching an armed point the leader **proposes a `ChaosMark` entry and waits for it to commit**, then calls `os._exit(137)` (an abrupt exit like SIGKILL). Because the mark is in the log, every replica knows the point has fired and no later leader fires it again; if the proposal fails (this replica lost leadership on the way) the failpoint is skipped. The agent restarts the dead replica from its disk a few seconds later. (This replaced a marker file in a shared directory, which does not exist across machines.)

| Failpoint | Fires | Plain | SecAgg |
|---|---|---|---|
| `before_open` | before `OpenRound` | yes | yes |
| `after_open` | right after `OpenRound` commits | yes | yes |
| `keys` | after key rosters are sent | | yes |
| `collecting` | after the first accepted update | yes | yes |
| `after_deadline` | collection closed, before aggregating | yes | yes |
| `unmasking` | after unmask requests went out | | yes |
| `after_aggregated` | after `Aggregated` commits | yes | yes |
| `after_committed` | after `Committed` commits | yes | yes |

Every point, armed or not, also emits a **`phase` event**; chaos scenarios can trigger on it (`at_phase`, chapter [05](05-codebase-and-operations.md)).

## 2.11 The randomized Raft simulator

[raft/sim.py](../dfl/raft/sim.py) runs the pure `RaftCore` on a simulated clock and a hostile network. A seed fully determines a run, so any failure replays exactly:

```
python -m dfl.raft.sim --seeds 10000 --nodes 3 --workers 8     # the gate: zero violations
python -m dfl.raft.sim --seeds 2000 --nodes 5 --workers 8
python -m dfl.raft.sim --seeds 1 --first 4711 -v               # replay one seed
```

Per seed: messages are dropped (up to 30%), duplicated, delayed and reordered; partitions come and go; nodes crash and restart with only their persistent storage; clients keep proposing. Each seed draws its own **fault profile**, including a "leader killer" and one-entry batches, because uniform random faults rarely hit the narrow interleavings behind classic bugs. **Half the seeds run with CheckQuorum off**: it damps leader churn, and churn is what exposes some bugs. A 20 s chaotic phase is followed by an 8 s quiet phase that must make progress.

| Check | How |
|---|---|
| Election safety | at most one leader per term |
| Log matching | checked incrementally after every step (bug B9 was checking only at the end) |
| Leader completeness | every entry committed so far is in each new leader's log |
| State machine safety | no two nodes apply different commands at one index |
| Applied = committed | every applied entry is in the applier's own log, in order |
| Liveness after heal | once faults stop, new commands commit |

A harness that never fails proves nothing, so [tests/test_raft.py](../tests/test_raft.py) plants classic bugs (voting twice in a term, voting for a stale log, committing an old-term entry by counting, a follower committing past what it verified, truncating on every append) and requires the simulator to catch each within a few hundred seeds.

Timing differs by use: the simulator keeps the paper's 150 to 300 ms election timeout and 50 ms heartbeat; deployment uses 1000 to 2000 ms and 100 ms ([config.py](../dfl/config.py) `deploy.raft`) because a Python coordinator can stall while aggregating. Results are in chapter [06](06-experiments-and-results.md).

## 2.12 Common confusions

- **Leader is not "the coordinator".** Every replica runs the coordinator program; only the Raft leader drives rounds, the others answer `NOT_LEADER` with a hint.
- **Committed is not applied.** Committed means durable on a majority; applied means the state machine ran it. `propose` returns after both.
- **A rejected command is still in the log**, as a no-op every replica rejects the same way.
- **A crashed leader may leave uncommitted entries** in its own log. They never took effect, which is why the post-run checkers trust only the prefix a majority agrees on.
- **Raft tolerates crashes, not liars.** A malicious coordinator is out of scope.
