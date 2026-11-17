# Distributed Federated Learning with a Consensus-Backed Coordinator

**Topic 26 · Siddarth Gottumukkula, Shlok Sand**

Federated learning moves training to the data: clients train locally and send only model
updates to a server that averages them. That one sentence hides four distributed-systems
problems, and this project is built around them:

1. **The server is a single point of failure.** If the coordinator dies mid-round, which updates
   counted, and can a successor finish the round without counting anything twice?
2. **The server is a privacy risk.** An individual update can be inverted back into the training
   images. Secure aggregation hides individual updates, but its unmasking step is itself a
   distributed protocol that must survive a coordinator crash.
3. **Clients can lie.** A few malicious clients can plant a backdoor in the global model.
4. **Clients are slow, flaky and non-identical.** Stragglers, crashes and skewed data decide how
   long a round takes and what the model converges to.

**Thesis.** Each of these is a guarantee we can state precisely, implement with a classic
distributed-systems mechanism (consensus, fencing, idempotency, threshold cryptography,
Byzantine-robust aggregation, deadlines), check automatically on every run, and break on
purpose. Every claim below comes with the checker that proves it and the experiment that
finds where it stops holding.

Everything is our own implementation (no FL framework). Libraries supply primitives only:
PyTorch for training, gRPC for transport, `cryptography` for X25519/AES-GCM/ChaCha20, Opacus
for the RDP accountant, Hugging Face for the base language model and text corpora. Citations are
author–year.

## Status of results (17 November 2026)

Several numbers below were measured before the two branches were merged and before the correctness
fixes of Section 5 went in. Each figure is marked here and again where it is discussed. **Final**:
stands as written. **Pre-fix / stale**: measured on code that has since changed; kept, labelled,
to be replaced. **Pending**: not run yet. Every command also takes `--dry-run`
(and `--backend slurm` for the cluster).

| Result | Figure / table | Status | Regenerate with |
|---|---|---|---|
| E0 emulation = deployment | `e0_modes.png`, `e0_summary.csv` | final for the pre-fix code; regression rerun pending | `python -m dfl.exp E0` |
| E1–E4 on MNIST | `e1_accuracy.png`, `e2_weighting_fedprox.png`, `e3_local_epochs.png`, `e4_stragglers.png` | final (specification baseline; too easy, Section 3) | `python -m dfl.exp E1` (`E2`, `E3`, `E4`) |
| E1–E4 on CIFAR-10, E1 on FEMNIST | `cifar_e1_*.png` …, `femnist_e1_*.png` | pending | `python -m dfl.exp E1 --variant cifar` (`--variant femnist`; `E2`/`E3`/`E4 --variant cifar`) |
| E5 failpoint matrix (70 fault runs) | `e5_failover.png`, `e5_summary.csv` | pre-fix; rerun pending | `python -m dfl.exp E5` |
| E5 chaos scenarios, 200-round integration run | none yet | pending | `python -m dfl.exp E5 --variant chaos` (`--variant integration --backend slurm`) |
| WS0 gate (mixed scenario, twice) | text only | pre-merge (teammate's fault proxy); rerun pending on our chaos engine | Appendix A |
| Raft simulator, 10,000 seeds | text only | pre-fix; rerun pending | `python -m dfl.exp RAFT` |
| E6 on MNIST | `e6_group_size.png`, `e6_summary.csv` | final, but degenerate by construction (Section 7) | `python -m dfl.exp E6` |
| E6 on CIFAR-10 (N = 100) | `cifar_e6_group_size.png` | pending | `python -m dfl.exp E6 --variant cifar` |
| E7 classic SecAgg cost | `e7_secagg_cost.png`, `e7_summary.csv` | final (classic only, n ≤ 80) | `python -m dfl.exp E7` |
| E7 classic vs SecAgg+ vs plain, n to 1000 | `e7_secagg_cost.png` | pending | `python -m dfl.exp E7 --variant large` |
| E8 defense × attack | `e8_asr.png`, `e8_accuracy.png`, `e8_summary.csv` | pre-change (seed 0, old FLTrust root set); 3-seed rerun pending | `python -m dfl.exp E8` (`--variant cifar`) |
| E9 gradient inversion | `e9_inversion.png`, `e9_inversion.csv` | final | `python -m dfl.exp E9 --variant inversion` |
| E9 DP accuracy vs ε, threshold and shadow MIA | `e9_accuracy_vs_epsilon.png` | pending | `python -m dfl.exp E9` (`--variant cifar`) |
| E10 (a) Dolly-15k sweep | `e10s_*.png`, `e10h_*.png` | pending | `python -m dfl.exp E10 --variant sweep_0.5b` (`--variant headline_1.5b`) |
| E10 (b) flat-adapter grid | `e10flat_fedlora.png` | pending | `python -m dfl.fedlora.run_flat --grid experiments/e10/flat_grid.yaml`, then `python analysis/e10.py flat` |
| E10 (b) deployed FedLoRA gate | text, `e10dep_deployment.csv` | pre-merge; re-confirm on the merged code | `python -m dfl.exp E10 --variant deploy` |
| E11 emulated and deployed FedBuff | `e11_async_vs_sync.png`, `e11_deploy.png`, `e11_*summary.csv` | stale (both FedBuff implementations changed); rerun pending | `python -m dfl.exp E11` (`--variant deploy`) |
| E12 unlearning | `e12_unlearning.png`, `e12_summary.csv` | final (the default point reproduces) | `python -m dfl.exp E12` |
| E13 compression, MNIST table | `e13_compression.png`, `e13_summary.csv` | stale (old compressor); rerun pending | `python -m dfl.exp E13 --variant mnist` (writes `mnist_e13_*`) |
| E13 compression, CIFAR-10 uplink and CHOCO-gossip | `e13_compression.png`, `e13_cgossip_*` | pending | `python -m dfl.exp E13` (`--variant gossip`) |
| E14 gossip and SWIM | `e14_*.png` | pending | `python -m dfl.exp E14` (`--variant churn`, `swim`, `crash`) |

---

## 1. System model

| | Assumption | What we tolerate | Out of scope |
|---|---|---|---|
| Coordinator | 3 replicas, crash-stop with restart from disk | any minority crashed or partitioned | Byzantine coordinators |
| Clients | crash, straggle, rejoin; a minority may be Byzantine | dropouts down to K per round; 10–30% attackers | Sybil attacks |
| Network | asynchronous, messages delayed / lost / reordered; partitions | anything Raft tolerates | — |
| Blob store | 2 nodes, crash-stop with restart from disk | one node down; a degraded (1-of-2) write is re-replicated by anti-entropy when the node returns | losing the only copy's disk before that re-sync (the write quorum is 1) |
| Server privacy | honest-but-curious server, semi-honest SecAgg | learns only group sums (SecAgg) | a lying server, side channels, collusion beyond threshold |
| Clipping | done on the client | honest clients | a malicious client skipping it (Section 10) |

Two execution modes run the **same plugin objects**: *emulation* (in-process, simulated clock,
hundreds of virtual clients) and *deployment* (separate OS processes over gRPC: 2 blob nodes,
3 Raft coordinator replicas, N clients, either on one machine or spread over SLURM or LAN nodes by
per-node agents, Section 5). E0 shows they produce bit-identical models (Section 4).

## 2. Design

**Control plane / data plane.** Model and update tensors go to a content-addressed, replicated
blob store (SHA-256 keys, 1 MB chunks, two replicas). The coordinator's Raft log carries only
small commands with blob hashes: `OpenRound`, `UpdateAccepted`, `KeysCommitted`,
`DeadlineExtended`, `SurvivorsCommitted`, `Aggregated`, `Committed`, `Aborted`, and `ChaosMark`
(a failpoint that fired, Section 5). A round's state machine is applied
**only from committed log entries**, so every replica, and every future leader, agrees on exactly
which updates a round contains. An entry the state machine rejects stays in the log as a no-op, and
the leader treats it as a definite rejection (`CommandRejected`), never as a success (fix B1).

**Round state machine.** `OPEN → (KEYS → SHARES, SecAgg) → COLLECTING → (SURVIVORS → UNMASKING,
SecAgg) → AGGREGATED → COMMITTED`, with two abort paths (fewer than K inputs; a SecAgg group
below threshold). A round closes at its deadline (with one extension when fewer than K have
arrived) or early once every cohort member is in. The state machine refuses `Aggregated` for a
SecAgg round until every group's survivor set is committed, so a faulty leader cannot close a
masked round unmasked, and a non-finite (NaN or inf) update aborts the round instead of
crash-looping the leader.

**Fencing and idempotency.** The messages that matter (`RoundStart`, `SubmitUpdate`, the SecAgg
messages including `Unmask`) carry a fence `(term, round_id)`; `Join` and `Heartbeat` carry only the
highest term seen. A client rejects
messages from an older term; the coordinator rejects submissions fenced by an older term
(`REJECTED_STALE_TERM`) or for a closed round (`REJECTED_LATE`). A client keeps every
submission of a round that has not committed and offers it again to a new leader, which answers
`DUPLICATE` if the earlier acceptance survived. It also keeps the newest fence it has seen for every
round, so an update rejected as stale-term is resubmitted under the newer fence instead of being
dropped (fix B2). Updates therefore count at most once (C2) and,
after a failover, are not silently lost.

**Client pipeline**, in a fixed order: train → clip → weight → noise → quantize → mask → upload.
Weighting comes *after* clipping (a deliberate change to the original plan): clipping bounds the
raw delta, and a weight ≤ 1 can then only shrink a client's influence, which keeps the DP
sensitivity at C.

**Determinism.** All randomness derives from one root seed via `derive_seed(root, *keys)`
(NumPy `SeedSequence`), keyed by client and round, never by arrival order or process. FedAvg
sums fixed-point int64 encodings (24 fractional bits) in client-id order, so the aggregate does
not depend on arrival order, machine, or which leader computed it. This is what makes C3 and C10
checkable bit for bit.

**Raft.** Our own implementation of the paper's Figure 2 as a pure state machine (`tick`,
`receive`, `propose`) driven by an asyncio gRPC node, with: a no-op on election, the
current-term commit rule (Figure 8; Ongaro and Ousterhout 2014), conflict-term backtracking,
match index in the reply, fsynced persistent state (including the directory after a rename) with
torn-tail repair, and two liveness additions motivated by our
chaos runs (Section 5): **CheckQuorum** (a leader that has not heard from a majority within an
election timeout steps down) and the **Section 6 rule** (ignore RequestVote while a live leader
is known), so a node rejoining after a partition cannot depose a healthy leader. A new leader
serves clients and drives rounds only once its election no-op has committed and been applied
(`wait_ready`, fix B3), so it acts on everything earlier leaders committed. Out of scope: snapshots,
membership changes, pre-vote.

**Invariant checkers.** Ten post-run checkers (C1–C10; C8 is enforced by the SecAgg test oracle)
run after every deployed run. They trust only the longest log prefix a majority of replicas agree
on. Live, incremental versions of C1, C2, C4–C7 and C9 (`L-C1` … `L-C9`) plus four liveness
monitors (longest leaderless interval, longest gap between commits, abort rate, recovery time after
each chaos fault) run in the collector and on the dashboard during a run.

| | Invariant | How it is checked |
|---|---|---|
| C1 | at most one leader per term | coordinator events from all replicas |
| C2 | an update counts only in its round, at most once | replayed log + submission audit |
| C3 | applied delta = aggregate of the logged inputs | recompute from blobs, compare bit for bit |
| C4 | replicas that applied round r agree on its model hash | per-replica logs |
| C5 | late or stale-term uploads are never accepted | audit vs logged deadlines and terms |
| C6 | a round commits only with ≥ K inputs | replayed log |
| C7 | no client reveals both SecAgg share types for one peer | client reveal logs, across leaders |
| C8 | masked sum = plain sum | enforced exactly by the SecAgg test oracle |
| C9 | unmasking only after survivor sets are committed | event times vs log indices |
| C10 | same config and seed ⇒ same final model | across runs |

## 3. The specification results (E1–E4)

All on MNIST with the CNN of McMahan et al. (2017) (1.66M parameters), N = 5 clients, K = 3, E = 2
local epochs, B = 32, η = 0.05, 50 rounds, 3 seeds. The dataset and model are our choice.

**Caveat for all of E1–E4: MNIST is too easy for this setup.** Every split reaches 98–99%, and the
largest gap to centralized training is 1.2 points (two-class), so most method differences sit inside
the seed spread. With N = 5 and every client selected every round, non-IID effects are barely
visible, and K never exercises partial participation (it only matters once clients drop out or
straggle, E4). The "95% of centralized" target is met trivially by every split. The CIFAR-10 reruns
(N = 100, cohort 20 per round, K = 14, 300 rounds, GroupNorm CNN) and FEMNIST (natural writer split)
are built and **pending**:

```sh
python -m dfl.exp E1 --variant cifar      # and --variant femnist
python -m dfl.exp E2 --variant cifar
python -m dfl.exp E3 --variant cifar
python -m dfl.exp E4 --variant cifar
```

The MNIST numbers below stay as the specification baseline.

**E1: FedAvg against a centralized baseline, IID and non-IID** (![](../figures/e1_accuracy.png)).
Centralized training reaches 99.30%. FedAvg matches it on IID data (99.27%) and loses little
under moderate label skew (Dirichlet α = 1.0 / 0.5: 99.24 / 99.22%); the cost appears only at
strong skew (α = 0.1: 98.96%, one seed 98.77%) and with two classes per client (98.14%). Bytes per
round are exactly 2 · P · 4 B · |S| = 66.5 MB, as predicted.

**E2: sample weighting and FedProx** (![](../figures/e2_weighting_fedprox.png)). Under quantity
skew, label skew (α = 0.1) and two-class splits, weighting by n_k vs uniform changes final
accuracy by under 0.1 points. FedProx (Li et al. 2020) with μ = 0.01 matches FedAvg; μ = 0.1 is worse everywhere
(−0.4 points under two-class skew) because it holds clients too close to a global model that is
itself far from their optimum.

**E3: local epochs trade computation for communication** (![](../figures/e3_local_epochs.png)).
On IID data, reaching 99% takes 6 rounds (399 MB) at E = 1 but 2 rounds (133 MB) at E = 10:
3× fewer bytes for 3× more computation. Under two-class skew more local epochs buy nothing:
97% takes about 14 rounds whatever E is, and 98% is never reached, because local models drift
apart (client drift) and the extra epochs are spent drifting.

**E4: stragglers and crashes** (![](../figures/e4_stragglers.png)). A 3× or 5× straggler
doubles the time to 30 rounds (450 s vs 215 s, simulated) at unchanged accuracy: a round closes
early only when the whole cohort is in, so a straggler holds every round to its deadline and is
then discarded as late. With K = 4 of 5, a straggler plus a crash leaves only 3 timely clients:
with a 3× straggler, deadline extensions still let all 30 rounds commit, but the run stretches
to 537 s; with a 5× straggler, liveness is lost (rounds keep aborting and the run stalls after 10
commits). Safety is never
violated: an aborted round changes nothing. The fix is over-selection (Section 9, E11).

## 4. Emulation and deployment agree (E0)

The same config and seed, once in-process and once as 10 processes over gRPC (3 Raft
replicas, 2 blob nodes, 5 clients), give **bit-identical final models for all 3 seeds** (identical SHA-256, maximum weight
difference 0.0; ![](../figures/e0_modes.png)). Because of this, the large sweeps (E6, E8, E9,
E13) run in emulation without hand-waving about transfer. E10 repeats the test on a language
model (Section 8).

The scope is plain FedAvg, IID, 20 rounds, no faults. Bit-identity needs the same floating-point
reduction order on both sides: the same device (the E0 config pins `device: cpu`, and deployed
clients train on the CPU by default) and matching intra-op thread counts (each deployed client
process limits itself to `cpu_count / (N + 1)` threads, fewer than the single emulation process
gets by default), so a rerun on other hardware must keep both matched. The result predates the
fixes of Section 5; `python -m dfl.exp E0` is kept as their regression check and is pending.

## 5. Fault tolerance (E5 and the chaos engine)

**E5: kill the leader in every phase** (![](../figures/e5_failover.png)). [**Pre-fix**: these
numbers were measured before the fixes listed below; to be rerun on the fixed code with
`python -m dfl.exp E5`.] There are eight injection points, two of them SecAgg-only (`keys`,
`unmasking`): before/after opening, during SecAgg key exchange, while collecting, after the
deadline, during unmasking, after aggregating, after committing. For each point and each mode
(plain, SecAgg), 5 trials:
**all 70 fault runs pass C1–C9**; a new leader is elected in 1.1–1.7 s (median) and the next
round commits 3–8 s after the crash. The failover time reflects the configured 1–2 s election
timeout (a Python coordinator can stall), not a limit of Raft. In 60 of 70 runs the final model is
bit-identical to the no-fault run with the same seed: the new leader resumes the round from the log
and recomputes the same aggregate (C3). The 10 exceptions are SecAgg kills during `after_open` and
`keys`: key material exchanged with the dead leader cannot be trusted, so the round aborts and
reopens (by design; re-keying on takeover was not built).
That is safe but shifts the round ids, which seed the training randomness.

A failpoint is now itself a Raft entry: before exiting, the leader proposes a `ChaosMark` and waits
for it to commit, so every replica knows the point has fired and no later leader fires it again
(this replaced a marker file in a shared directory, which does not exist across machines). Every
point, armed or not, also emits a `phase` event that chaos scenarios can wait on.

**Raft torture harness.** An in-process simulator with deterministic seeds drops, duplicates,
delays and reorders messages, partitions the cluster, and crashes and restarts nodes, with a
fault profile drawn per seed (including a leader-killer profile and one-entry batches). It checks
election safety, log matching, leader completeness and state-machine safety after every event;
log matching used to be checked only at the end of a run and is now checked incrementally after
every flush (fix B9). [**Pre-fix**:]
10,000 seeds passed before that change; the run is to be repeated on the fixed code
(`python -m dfl.exp RAFT`: 10,000 seeds with 3 replicas and 2,000 with 5). Five planted bugs are
each caught within a few hundred seeds: voting twice in
a term, voting for a candidate with a stale log, committing an old-term entry by counting replicas
(the Figure 8 bug), a follower committing past the entries it verified, and truncating a log on
every AppendEntries. Half the seeds run with CheckQuorum off, because the leader churn it damps is
what exposes some of these bugs. The simulator's election timeouts (150–300 ms) are shorter than
the deployment's (1–2 s).

**Correctness fixes after the E5 and Raft numbers.** A code audit after those runs found bugs that
none of them had triggered. All are fixed and have unit tests; none has yet been exercised by a
rerun:

| | Problem | Fix |
|---|---|---|
| B1 | `propose()` reported success when the state machine rejected the entry, so a rejected update could be ACKed | `CommandRejected`: a rejected entry is a definite rejection; other rejected proposals abort the round |
| B2 | an update rejected with `REJECTED_STALE_TERM` was never resubmitted, so it was lost | the client keeps the newest fence per round and resubmits the same blob under it |
| B3 | a new leader drove rounds before its election no-op had committed | `wait_ready()`: commit index ≥ no-op index and everything applied; until then `NOT_LEADER` |
| B4 | aggregation read the live accepted set, which a late accept could change | the round is closed under the submit lock and aggregated from a snapshot; a mismatch aborts |
| B5 | a recompute-hash mismatch on resume raised, crash-looping every new leader | the logged aggregate blob is authoritative; a recompute only verifies it (event `recompute_mismatch`); abort only if the blob is missing and the recompute differs |
| B6 | the adaptive-deadline history was lost on failover | arrival times and round open times are logged; `DeadlinePolicy.rebuild` replays them |
| B7 | `Unmask` ignored the fence term; missing fsyncs of the client's highest term and of directories after a rename | fence check on `Unmask`; `fsync` of the term file and the directory |
| B9 | the Raft simulator checked log matching only at the end | incremental check after every flush |

Further fixes from the same audit: non-finite updates abort the round, the state machine refuses
`Aggregated` for a SecAgg round before its survivor sets are committed, failpoints are committed
`ChaosMark` entries, a restarted blob node re-replicates missing blobs from its peer, and deployed
clients default to the CPU. (B8 was a packaging fix.) The teammate's CheckQuorum and
vote-disruption guard (above) are in the merged code as well.

**Chaos engine (WS0).** Our own userspace implementation (no root, no `tc netem`, so it also runs
on the SLURM cluster). Scenarios are seeded YAML timelines keyed on time, rounds or phases, for
example (from `experiments/chaos/mixed.yaml`):

```yaml
failpoints:
  - {round: 8, point: after_aggregated}      # leader exits at an exact point
timeline:
  - at_phase: {round: 14, phase: collecting}
    action: partition
    target: leader
    for: 20
  - at_round: 22
    action: netem
    src: proc:client2
    params: {rate_kbit: 4000}
```

Network faults are real: every directed link (client → replica, client → blob node, replica →
replica) dials its node's TCP proxy (through a logical-to-physical route table), and the proxy
applies the link's current rule to each chunk in both directions: delay and jitter (never
reordering), token-bucket bandwidth, loss as retransmission-like stalls or connection resets, and
partitions (blackhole or reject). Per-node agents kill, pause, restart and resume processes.
Failpoints and Byzantine switches (`action: byzantine`) compile into the run config, so they fire at
exactly that point on every run; an `at_phase` fault lands a poll interval (about 0.5 s) after the
leader logs the phase. Every injected fault is logged as a `chaos` event. Nothing sleeps to fake a
fault. The live checkers, a Prometheus endpoint and a dashboard (`python -m dfl.obs.dashboard`:
cluster grid, phase timeline with chaos overlay, accuracy and backdoor ASR, checker board) follow
the run as it happens or replay a finished one. This replaced the teammate's fault proxy and
dashboard at the merge.

**Multi-node deployment.** The same plan / agent / proxy path runs on one machine
(`python -m dfl.deploy.local`, optionally `--hosts 3` loopback hosts) or across machines: on SLURM,
`scripts/slurm/deploy.sbatch` writes a plan (roles and ports per node), starts one agent per node,
plays the scenario from the first node, and at the end pushes every node-local state directory to
the shared file system and merges it into the usual run layout for the checkers
(`python -m dfl.deploy.collect push` / `merge`). A few LAN machines use the same agents through
`python -m dfl.deploy.lan`. A Docker image and compose file (`deploy/docker/`) run the same agents
in containers as an optional extra, Linux with root only. The multi-node path has been tested on a
laptop through the same plan; the cluster smoke runs are pending.

**The WS0 gate: 50 rounds under a mixed scenario** (3 leader kills in different phases, a leader
partition and heal, a 2 s ± 0.5 s client link, a 4 Mbit/s client link, a permanent client crash).
[**Pre-merge**: measured on the teammate's branch with its fault proxy; to be rerun with our chaos
engine on the merged code, Appendix A.]
Every checker is green, and **two independent runs agree round by round and on the final model
hash (C10)**, despite different leaders being killed and elected in each.

The chaos runs found three liveness gaps that unit tests had not, each fixed and kept as a
regression scenario:

1. *Acknowledged but not committed.* A leader accepted updates and then lost leadership before
   the accept entries committed; clients considered them acknowledged, so the next leader
   resumed with none and aborted the round. Fix: clients keep and re-offer every submission of
   an uncommitted round (the new leader answers `DUPLICATE` if it survived).
2. *Empty cohorts after failover.* A new leader knows clients only once they re-join it. Fix: a
   new leader waits (at most 2 × the dead-client timeout) for the previous round's contributors.
3. *Deposed but busy.* Raft stepped a leader down promptly, but its round driver only noticed at
   its next proposal, 17 s later, while still answering clients. Fix: the driver is cancelled the
   moment Raft steps down, and Raft gained CheckQuorum and the Section 6 vote rule.

Before the fixes, two runs of the mixed scenario diverged at round 20 (two aborted rounds). After
them: zero aborted rounds and identical models. All three fixes are in the merged code.

## 6. Privacy: secure aggregation and differential privacy

**SecAgg with consensus-backed unmasking.** The semi-honest variant of Bonawitz et al. (2017):
pairwise masks from X25519
key agreement and ChaCha20, self-masks, Shamir shares over GF(2^521 − 1), masks mod 2^32 over
updates quantized with a scale chosen so a group sum cannot wrap. It omits the active-adversary
additions (no signatures on key advertisements, no ConsistencyCheck round), which matches the
honest-but-curious server of Section 1. Because the server never sees an individual update, sample
weighting is done by the client: it uploads `w·Δ` with `w = n_k / 65536 ≤ 1` and the weight as an
extra coordinate, and the server divides the group sum by the summed weight. The protocol's safety
rests on one rule: the server may learn, for each client, shares of its *secret key* (if it dropped)
or of its *self-mask seed* (if it survived), **never both**. Under failover that rule needs consensus:
the survivor set is committed to the Raft log **before any unmask request** (C9), and each client
persists which share type it revealed for each peer and refuses the other type to any later
leader (C7). `Unmask` requests are now fenced by term like every other round message (fix B7).
Both invariants held in every (pre-fix) E5 run, including the leader killed mid-unmasking.

**SecAgg+.** Following Bell et al. (2020), a group can replace the complete masking graph by a
random Harary graph of degree k = 2⌈log2 n⌉ (capped at n − 1): a client exchanges keys, shares and
pairwise masks only with its k neighbours, and each secret is reconstructed from t of the k + 1
shares in that client's neighbourhood, t = max(2, ⌈t_frac · k⌉ + 1). The log stores only the degree;
the leader and every client recompute the graph from (seed, round, group, sorted members), and a
client refuses to proceed if the neighbours the leader names differ (`check_graph`). Before sending
any unmask request the leader checks that the committed survivor set can rebuild every needed
secret (the neighbourhood of each survivor, itself included, and the neighbours of each dropped
client contain at least t survivors); a group that fails the check aborts without asking for
shares.

**E7: what SecAgg costs** (![](../figures/e7_secagg_cost.png)). Classic SecAgg: client cost grows
linearly with
group size (0.04 s at n = 5, 1.5 s at n = 80); server unmasking is 2 s at n = 80 with no dropouts
but 31 s at 30% dropout, because each dropped client's pairwise masks must be regenerated from its
reconstructed key. Upload overhead is at most 0.28%. Groups of g (rather than one group of the
whole cohort) bound both costs, at a robustness price (Section 7). A small local benchmark at
n ≤ 40 gives a log-log slope of per-client cost against n of about **1.0 for classic SecAgg and 0.28
for SecAgg+**. [pending: the classic vs SecAgg+ vs plain-sum sweep to n = 1000,
`python -m dfl.exp E7 --variant large`, which replaces the figure.]

**E9: what an honest-but-curious server sees.** The Inverting Gradients attack of Geiping et al.
(2020) (cosine loss + TV prior; cf. Zhu et al. 2019) on one FedSGD update of the McMahan CNN
(![](../figures/e9_inversion.png)):

| what the server sees | PSNR | SSIM |
|---|---|---|
| one client's update, 1 image | 32.8 dB | 0.94 |
| one client's update, batch of 4 | 31.0 dB | 0.92 |
| clipped + noise, m = 10⁻³ | 28.9 dB | 0.90 |
| clipped + noise, m = 10⁻² | 17.2 dB | 0.62 |
| one client's distributed-DP share (σ = 1, K = 14) | 10.3 dB | 0.01 |
| SecAgg sum of 20 single-image updates | 25.6 dB | 0.84 |

Plain updates give the digit back almost exactly. A client's distributed-DP noise share destroys
the reconstruction. The SecAgg row is a caveat worth stating plainly: at one SGD step from
initialization, with all labels known, the *sum* of 20 single-image updates still inverts to
recognizable digits. SecAgg hides who contributed what, not what the batch contained. Real FedAvg
rounds (many local steps on many images) are far harder to invert, but the protection that holds
in the worst case is DP.

**E9: what privacy costs in accuracy.** [pending: `python -m dfl.exp E9` (MNIST) and
`python -m dfl.exp E9 --variant cifar`. Client-level
DP-FedAvg (McMahan et al. 2018) with central vs distributed noise, 20 / 100 / 500 clients per round
out of 1000, σ from 0.3 to 2.0, ε at δ = 10⁻⁵ from the Opacus RDP accountant (Mironov 2017), plus
membership inference on every final model: the loss-threshold attack (Yeom et al. 2018) and a
shadow-model attack (Shokri et al. 2017; `dfl.privacy.shadow`, now generic over the dataset, so it
also attacks the CIFAR grid); figure
`figures/e9_accuracy_vs_epsilon.png`.] Distributed noise is sized for K = 0.7 × cohort survivors,
so with no dropouts the realized noise is √(cohort / K) ≈ 1.2× the central noise (1.43× the
variance) for the same ε:
that is the price of tolerating dropouts without weakening ε, and it must be stated next to any
central-vs-distributed gap.

## 7. Robustness (E6, E8)

**E8: which defense survives which attack.** 20 clients, Dirichlet(0.5), 20 rounds; attacks:
label flip, sign flip (×4), backdoor (pixel trigger, boosted ×3; Bagdasaryan et al. 2020), ALIE
(Baruch et al. 2019), and an adaptive backdoor
scaled to the benign median norm; defenses: coordinate median and trimmed mean (Yin et al. 2018),
Krum and Multi-Krum (Blanchard et al. 2017), norm clipping, FLTrust (Cao et al. 2021)
(![](../figures/e8_asr.png), ![](../figures/e8_accuracy.png)).
[**Pre-change**: numbers below are seed 0 only, and FLTrust's 100-sample root set was then drawn
from the training pool, so it could overlap client shards. The root set is now carved out of the
held-out test data (and removed from evaluation). The grid now has 3 seeds plus ALIE with z = 1 and
z = 2 at 20% attackers (378 runs); rerun pending with `python -m dfl.exp E8`, CIFAR-10 with
`--variant cifar`.]

* Undefended FedAvg diverges under sign flip at 10% attackers, and a backdoor reaches **100%
  attack success while clean accuracy stays at 98–99%**, the reason backdoors are dangerous.
* Coordinate median and trimmed mean hold at 10–20% attackers.
* Krum resists the backdoor but costs about 7.5 points of clean accuracy under non-IID data,
  because it keeps one client's update and that client's data is skewed. Krum's guarantee needs
  n > 2f + 2 inputs; each round now logs `krum_guarantee` (false when it does not hold).
* Norm clipping does not stop the backdoor: a backdoor does not need a large update.
* The adaptive attacker (who knows the defense) breaks Multi-Krum, and FLTrust fails at 30%
  (FLTrust numbers pre-date the root-set change).
* ALIE with the paper's z (≈ 0.13 here) sits almost on the benign mean and does nothing; runs
  with z = 1 and z = 2 show where it starts to bite [pending].

**E6: privacy vs robustness.** Robust aggregation cannot see individual updates under SecAgg; it
runs across group sums of size g (![](../figures/e6_group_size.png)). With 20% backdoor attackers,
median aggregation keeps the attack success at 1.5% at g = 1 (no privacy), 28% at g = 2, and
about 100% from g = 5: once most groups contain an attacker, every group mean is poisoned and
there is nothing left for the median to reject. Trimmed mean already fails at g = 2. **The group
size is a privacy dial that is also a robustness dial**, and they turn in opposite directions.

This outcome is predicted, not surprising. A group of g clients is poisoned if it holds at least one
attacker, so with attacker fraction f a fraction **1 − (1 − f)^g** of the groups is poisoned:
for f = 0.2 that is 36% at g = 2 and 67% at g = 5 (72% exactly for 4 attackers among 20 clients),
so the robust rule faces a far larger effective attacker fraction than f. On top of that the MNIST
design is degenerate: with 20 clients, g = 5 leaves **4 group means and g = 10 only 2**. The median of
4 values is the mean of the middle two, trimmed mean with β = 0.25 drops one value at each end and
returns the same thing, and with 2 values both are the plain mean; median and trimmed mean
therefore coincide at g ≥ 5 (identical rows in `e6_summary.csv`) and collapse to (near) the mean
by construction. Krum would need n_groups > 2f′ + 2 with f′ the number of poisoned groups: with 4
groups not even one poisoned group is tolerated. Each round now logs `groups` and `poisoned_groups`,
and `analysis/e6.py` plots the measured poisoned fraction beside the ASR. [pending: the CIFAR-10
rerun with N = 100, cohort 50 (so 10 groups even at g = 5), g ∈ {1, 2, 5, 10, 25},
f ∈ {0.1, 0.2}, FedAvg / median / trimmed mean / Krum, 3 seeds:
`python -m dfl.exp E6 --variant cifar`.]

## 8. Federated LoRA on a language model (E10)

LoRA (Hu et al. 2022) adapters on Qwen2.5, compared under four aggregation rules:

* **Naive** LoRA averages A and B separately; the average of products is not the product of
  averages, so aggregation is inexact (the run logs the aggregation error).
* **FFA-LoRA** (Sun et al. 2024) freezes A at a seed-derived init shared by everyone and trains
  only B, so averaging is exact, and it sends half the bytes.
* **FLoRA** (Wang et al. 2024) stacks the clients' adapters, which equals summing B_k A_k exactly,
  and merges the result into the base weights; the stacked rank grows with the number of clients,
  and clients may use different ranks.
* **Full fine-tuning** is the bytes reference: 2 GB per client per direction per round, against
  1.6 MB for an FFA-LoRA adapter at rank 8.

E10 has two setups that share these rules but not their code path.

**(a) Emulation sweep on Dolly-15k** (`dfl.fedlora.run`, PEFT). Qwen2.5-0.5B, 24 clients, cohort 8,
K = 6, 30 rounds, rank 16, the 8 Dolly instruction categories as domains, split Dirichlet(0.5) or
one category per client; naive / FFA / FLoRA / full, FLoRA with mixed client ranks 4 / 8 / 16, and a
centralized LoRA reference; then a 1.5B headline (one category per client, 50 rounds, 3 seeds).
Metrics: perplexity (mean and worst category), ROUGE-L, bytes per round.
[pending: `python -m dfl.exp E10 --variant sweep_0.5b` and `--variant headline_1.5b`; figures
`figures/e10s_*.png`, `figures/e10h_*.png`.]

**(b) Deployable flat adapters on 6 text domains** (the teammate's path: `dfl.workloads`,
`dfl.fedlora.lora`, `dfl.fedlora.textdomains`; settings under `fedlora.deploy.*`).
Qwen2.5-0.5B-Instruct, LoRA on the attention projections, 6 clients each holding one text
domain (math word problems, Python code, PubMed abstracts, Wikipedia, chat dialogue, news), so
the data is strongly non-IID. The grid (naive / FFA / FLoRA / full / local-only at rank 8, naive and
FFA also at ranks 4 and 16; 2 seeds, 18 runs) runs in one process:
`python -m dfl.fedlora.run_flat --grid experiments/e10/flat_grid.yaml`, then
`python analysis/e10.py flat`. [pending: perplexity per domain, bytes and wall clock per round;
figure `figures/e10flat_fedlora.png`.]

**The E10 gate (setup b, deployed).** [**Pre-merge**: measured on the teammate's branch; to be
re-confirmed on the merged code with `python -m dfl.exp E10 --variant deploy`, which runs the
deployment and then its emulated twin, and `analysis/e10.py deployed` compares them.]
20 FFA-LoRA rounds ran through the 3-replica Raft control plane and the blob
store with 4 client processes sharing one 8 GB GPU (each client trains in a short-lived process
under a GPU lock, so an idle client holds no GPU memory). Every checker passes, mean held-out
perplexity over the 4 domains falls from 9.87 to 7.95, and **the deployed adapter is bit-identical
to the emulated one**: E0's guarantee holds for LLM fine-tuning too.

## 9. Beyond the plan: async, unlearning, compression, gossip

**E11: async FedBuff vs sync FedAvg** (Nguyen et al. 2022) (![](../figures/e11_async_vs_sync.png)).
[**Stale**: both FedBuff implementations changed after these numbers. The emulated one is now
like-for-like with the synchronous federation (the configured aggregator with sample weights, the
same `sim.*` fault model, DP transforms and metrics; the grid gains `clean` / `faulty` profiles and
central-DP variants), and the deployed one applies the staleness discount on the leader, from each
update's logged `base_round`, instead of on the client, so every replica recomputes the same
discounted aggregate and a client cannot skip its discount. Both reruns
are pending: `python -m dfl.exp E11` and `python -m dfl.exp E11 --variant deploy`.]
20 clients, 8 of
them 2–5× slower, the same budget of about 600 client updates. Sync FedAvg waiting for its
cohort takes 33 s (simulated) to reach 98%; over-selection (13 picked, first 10 kept) 23 s;
FedBuff 17 s with a buffer of 10 and 11 s with a buffer of 5, at equal final accuracy (99.1%).
Updates arrive with staleness mostly 0–2 and are scaled by 1/√(1 + τ).

FedBuff also runs in the deployment: every live client trains continuously on the newest model,
a round closes as soon as its buffer is full, and later arrivals are told to resubmit to the next
round, so the log never holds an input the aggregate missed (C3). With 10 client processes, 4 of
them 2–5× slower, and the same 150 client updates, **async reaches the same 98.3% as sync in a
third of the wall clock** (57 s vs 177 s; 98% at 41 s vs 156 s; ![](../figures/e11_deploy.png)),
with every checker green. One design detail mattered: the staleness discount must scale the
*update*, not its aggregation weight. Our first version put it in the weight, and the weighted
average divided it back out whenever the whole buffer was stale, which made accuracy oscillate by
±3%. FedBuff is plain mode only: SecAgg needs a synchronous cohort, which the configuration
validator enforces.

**E12: unlearning a client** (![](../figures/e12_unlearning.png)). The client to forget holds
canaries (noise images with random labels) and joins at round 10 of 30. Membership inference on
its canaries gives AUC **0.80** before unlearning. Afterwards:

| | MIA AUC | test acc. | client compute vs retrain |
|---|---|---|---|
| full retrain | 0.53 | 99.24% | 1.00 |
| exact rollback | 0.53 | 99.24% | 0.67 |
| FedEraser | 0.53 | 99.17% | 0.17 |

Exact unlearning rolls back to the checkpoint before the client's first round and re-executes
the remaining rounds without it. Because all randomness is keyed by (seed, client, round), this
**reproduces full retraining bit for bit in 3 of 3 seeds**, at two thirds of the cost. FedEraser
replays stored updates with calibrated directions (FedEraser, Liu et al. 2021) at a sixth of the
cost and forgets just as well
here, at a 0.07-point accuracy cost. These numbers stand on the merged code (the default point
reproduces); `python -m dfl.exp E12` also sweeps the join round, local epochs and FedEraser's
interval.

**E13: update compression (WS7)** (![](../figures/e13_compression.png)). Two settings share one
compressor module: the FL uplink (clients compress their upload) and the model exchange of
CHOCO-gossip (Koloskova et al. 2019), with top-k and rand-k sparsification, QSGD (Alistarh et al.
2017), 8-bit and scaled sign, each optionally with error feedback (Stich et al. 2018).
[**Stale**: the MNIST table below was produced with the teammate's earlier compressor. The merged
code uses ours, which counts bytes differently (top-k sends a d-bit mask when that is smaller than
int32 indices; QSGD sends one norm per 512-coordinate bucket and uses s = 2^bits − 1 levels) and
compresses the upload after the DP transforms (clip, weight, noise). To be rerun with
`python -m dfl.exp E13 --variant mnist` (writes `figures/mnist_e13_*`); the CIFAR-10 uplink grid
(N = 100, cohort 20) and the CHOCO-gossip grid are pending: `python -m dfl.exp E13` and
`python -m dfl.exp E13 --variant gossip`.] The McMahan CNN, 10
clients, 5 per round, Dirichlet(0.5), 30 rounds, 3 seeds:

| uplink | MB per round | compression | final accuracy |
|---|---|---|---|
| float32 | 33.3 | 1× | 99.16% |
| 8-bit | 8.3 | 4× | 99.15% |
| QSGD, 16 levels | 6.2 | 5.3× | 99.11% |
| QSGD, 4 levels | 4.2 | 8× | 98.95% |
| top-10% + error feedback | 6.7 | 5× | 99.16% |
| top-1% + error feedback | 0.67 | 50× | 99.05% |
| top-1%, no error feedback | 0.67 | 50× | 98.96% |
| top-0.1% + error feedback | 0.067 | 500× | 98.65% |

Sparsification with error feedback dominates the Pareto front: top-10% loses nothing at 5×, and
top-1% gives up 0.1 points for 50×. Error feedback is worth 0.1 points at 1% density, since without
it the 99% of each update left behind is lost for good rather than delayed. These compressors are
plain mode only: top-k and QSGD break the dense fixed-point vectors SecAgg masks, and the
configuration validator rejects the combination.

**E14: gossip learning with SWIM membership (WS6)**: no coordinator at all. D-PSGD (Lian et al.
2017) and its asynchronous form AD-PSGD (Lian et al. 2018) over ring, torus, random-regular,
exponential and complete topologies with Metropolis weights, and SWIM (Das et al. 2002) for
membership and failure detection. [pending: accuracy vs messages and consensus distance vs spectral
gap per topology (`python -m dfl.exp E14`, variant `topo`), accuracy under churn
(`--variant churn`), SWIM detection time and false positives vs message loss in a discrete-event
simulator (`--variant swim`), and 3 of 16 nodes crashing, detection delay × stale-model mixing vs
timeout (`--variant crash`); figures `figures/e14_*.png`.]

## 10. Limitations and threats to validity

* **Client-side clipping.** A malicious client can skip clipping and DP noise, and under SecAgg
  the server cannot check norms. Our defense is robust aggregation across group sums, which E6
  shows weakens as groups grow. Zero-knowledge norm proofs (RoFL) are the real fix; out of scope.
* **Honest-but-curious server only; semi-honest SecAgg.** We implement the semi-honest variant of
  Bonawitz et al.: no signatures on key advertisements and no ConsistencyCheck round. A malicious
  server could lie about survivor sets; the committed survivor set protects against a *failing*
  server, not a lying one.
* **Client-reported weights.** Under SecAgg the client pre-scales its update by its own weight;
  the server only checks the weight against the sample count the client also reports.
* **FLTrust assumes clean server data.** FLTrust needs the server to hold a small clean root
  dataset (100 samples here, carved from the held-out test data), which sits uneasily with "the
  server never sees data"; its E8 numbers also pre-date that carve-out.
* **Grouping amplifies poisoning.** Robust aggregation over SecAgg groups faces a poisoned-group
  fraction of 1 − (1 − f)^g, and needs enough groups to work at all (E6); with SecAgg on, the
  validator requires at least two groups for a robust rule.
* **Continuous-noise approximation.** Distributed DP adds Gaussian noise and then rounds to the
  fixed-point grid; the accountant analyses the continuous Gaussian. The Distributed Discrete
  Gaussian mechanism would make this exact. Noise sized for K survivors over-noises by
  cohort / K in variance when everyone survives.
* **Sampling assumption.** The RDP accountant assumes Poisson sampling of clients; we sample a
  fixed-size cohort without replacement, the usual approximation.
* **Inversion is a worst case.** E9's attack uses one SGD step at initialization with labels
  known. It shows what can leak, not what typically does.
* **Data plane.** The blob store accepts a write that reached only one of its two nodes; anti-entropy
  re-replicates it when the other node returns, but a disk lost before that loses the blob.
* **Raft scope.** No snapshots or log compaction inside Raft, no membership changes, no pre-vote
  (CheckQuorum and the Raft paper's Section 6 vote rule cover the disruption pre-vote would
  prevent). SecAgg
  rounds whose leader dies during key exchange abort rather than re-key.
* **Pre-fix and pre-merge numbers.** E0, E5, the WS0 gate, the Raft simulator, E8 and the E10 gate
  were measured before the fixes of Section 5 or before the merge; E11 and E13 on implementations
  that have since changed. They are labelled where they appear and in the status table.
* **Deployment hardware.** Every deployment result so far ran as separate processes on one laptop
  with faults injected per link. The multi-node launcher (SLURM `deploy.sbatch`, per-node agents
  and userspace chaos proxies, collect and merge; a LAN helper; optional Docker on Linux with root)
  is built and tested through the same plan on one machine, but the 1-node and 3-node cluster smoke
  runs and the 200-round integration run are pending. Failover times reflect the 1–2 s election
  timeout. Timing results (E4, E11) are simulated or single-machine.
* **MNIST and a small CNN.** Every E1–E4 split reaches 98–99%, so these runs barely separate
  methods; robustness and privacy numbers (E6, E8, E9) would shift on harder data, where
  memorization and backdoors are easier. The CIFAR-10 and FEMNIST reruns are pending.

## Appendix A: reproducing every figure

Each figure is produced by `analysis/<exp>.py` from the run directories under `runs/`, and each
summary CSV next to a figure lists the run id of every run behind it. Each run directory holds
the fully resolved config (and its hash), git SHA, seed, split manifest and hash, per-round
metrics, and the final model hash.

Every experiment runs by ID through `experiments/registry.yaml`:
`python -m dfl.exp <ID> [--variant V] [--seeds ...]` runs the steps and then the analysis script;
`--dry-run` lists the runs, `--backend slurm` prints the `sbatch` commands, and
`python -m dfl.exp --list` shows every variant with its run count.

| Experiment | Command |
|---|---|
| E0 | `python -m dfl.exp E0` (= `python -m dfl.deploy.experiments e0 --seeds 0 1 2`) |
| E1 | `python -m dfl.exp E1` (MNIST), `--variant cifar`, `--variant femnist` |
| E2, E3, E4, E6, E8 | `python -m dfl.exp <ID>` (MNIST), `--variant cifar` |
| E5 | `python -m dfl.exp E5` (failpoints, = `python -m dfl.deploy.experiments e5 --trials 5`), `--variant chaos`, `--variant integration` |
| E7 | `python -m dfl.exp E7` (n ≤ 40, paper-size model), `--variant large` (n to 1000) |
| E9 | `python -m dfl.exp E9` (grid, inversion, shadow MIA), `--variant cifar`, `--variant inversion`, `--variant shadow` |
| E10 | `python -m dfl.exp E10 --variant sweep_0.5b` (`smoke`, `headline_1.5b`); flat grid: `python -m dfl.fedlora.run_flat --grid experiments/e10/flat_grid.yaml` (= `--variant flat`); deployed: `python -m dfl.exp E10 --variant deploy` (`deploy_smoke` on CPU) |
| E11 | `python -m dfl.exp E11` (emulation), `--variant deploy` |
| E12 | `python -m dfl.exp E12` |
| E13 | `python -m dfl.exp E13` (CIFAR-10 uplink), `--variant gossip`, `--variant mnist` |
| E14 | `python -m dfl.exp E14` (topologies), `--variant churn`, `--variant swim`, `--variant crash` |
| WS0 gate | `python -m dfl.deploy.local --config experiments/e5/base.yaml --replicas 3 --hosts 3 --scenario experiments/chaos/mixed.yaml name=chaos_mixed rounds=50` (twice), then `python -m dfl.checkers.post <first run> <second run>` |
| Raft harness | `python -m dfl.exp RAFT` (= `python -m dfl.raft.sim --seeds 10000 --workers 8`, then 2,000 seeds with `--nodes 5`) |

## Appendix B: the live demo

Five acts plus an optional sixth, each one chaos scenario starting from a pre-trained checkpoint
and ending on the post-run and live checkers with one green or red banner
(`python scripts/demo/demo.py prepare` once, then `python scripts/demo/demo.py act1` … `act6`; each
act starts the dashboard, `python -m dfl.obs.dashboard`, and streams the run into it;
`scripts/demo/README.md` is the runbook): (1) emulation and a 3-replica deployment give the same
final model hash; (2) the leader is killed at several phases and the new one resumes from the log
and recomputes the same aggregate; (3) SecAgg+ with a client dying after sharing keys and the
leader killed during unmasking, C7 and C9 green; (4) a backdoor under FedAvg vs grouped robust
aggregation, in emulation or, with `act4 --deployed`, as real Byzantine client processes switched
on by the scenario's `byzantine` event with the backdoor success rate live on the dashboard;
(5) mixed chaos (slow links, partitions, a kill and a pause) on three loopback hosts; (6, optional, GPU)
FedLoRA rounds through the same control plane, adapter bytes vs full-model bytes, and a prompt
answered before and after. `demo.py record` and `replay` keep a recorded backup of every act.
