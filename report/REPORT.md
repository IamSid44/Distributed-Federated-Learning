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

## Status of results (1 December 2026)

Every result below was measured on the merged code with the fixes of Section 5, on 18–19 November
(GPU server and SLURM CPU cluster), with three seeds unless stated. The MNIST specification runs
(E1–E4, E6) and the gradient inversion were rerun on 1 December on the final code because their raw
runs had not been archived. E1, E4 and E6 moved by at most 0.05 points; in E2 and E3 a few final-round
values moved by up to 1.7 points where a single seed dips at the last round (inside the seed spread, the
last-five-round averages agree); the inversion PSNRs moved by up to 5 dB. No conclusion changed. Every raw run is in `runs/_archive/` (and the private HF dataset). **Final**: stands as written.
**Superseded**: measured, but replaced by a better-designed rerun (stated where it is
discussed). Every command also takes `--dry-run` (and `--backend slurm` for the cluster).

| Result | Figure / table | Status | Regenerate with |
|---|---|---|---|
| E0 emulation = deployment | `e0_modes.png`, `e0_summary.csv` | final (3 of 3 seeds bit-identical) | `python -m dfl.exp E0` |
| E1–E4 on MNIST | `e1_accuracy.png`, `e2_weighting_fedprox.png`, `e3_local_epochs.png`, `e4_stragglers.png` | final, rerun 1 Dec (specification baseline; too easy, Section 3) | `python -m dfl.exp E1` (`E2`, `E3`, `E4`) |
| E1–E4 on CIFAR-10, E1 on FEMNIST | `cifar_e1_*.png` …, `femnist_e1_*.png` | final | `python -m dfl.exp E1 --variant cifar` (`--variant femnist`; `E2`/`E3`/`E4 --variant cifar`) |
| E5 failpoint matrix (80 fault runs) | `e5_failover.png`, `e5_summary.csv` | final | `python -m dfl.exp E5` |
| E5 chaos scenarios, 200-round integration run | text | final (all checkers green) | `python -m dfl.exp E5 --variant chaos` (`--variant integration --backend slurm`) |
| Integration run, systems view (round phases, fault costs, control vs data plane) | `sys_integration.png`, `sys_summary.csv`, `sys_faults.csv` | final | `python analysis/systems.py` |
| WS0 gate (mixed scenario, twice) | text | final: C10 fails under partitions (Appendix A) | Appendix A |
| Raft simulator, 10,000 seeds | text, `figures/raft_sim_summary.log` | final | `python -m dfl.exp RAFT` |
| E6 on MNIST | `e6_group_size.png`, `e6_summary.csv` | final, rerun 1 Dec, but degenerate by construction (Section 7) | `python -m dfl.exp E6` |
| E6 on CIFAR-10 (N = 100) | `cifar_e6_group_size.png`, `cifar_e6_summary.csv` | final | `python -m dfl.exp E6 --variant cifar` |
| E7 classic vs SecAgg+ vs plain, n to 1000, and SecAgg+ abort rate | `e7_secagg_cost.png`, `e7_summary.csv` | final | `python -m dfl.exp E7 --variant large` |
| E8 defense × attack, MNIST and CIFAR-10 | `e8_*`, `cifar_e8_*` | final (3 seeds, 378 runs each) | `python -m dfl.exp E8` (`--variant cifar`) |
| E9 gradient inversion | `e9_inversion.png`, `e9_inversion.csv` | final, rerun 1 Dec | `python -m dfl.exp E9 --variant inversion` |
| E9 DP accuracy vs ε, threshold and shadow MIA | `e9_*`, `cifar_e9_*` (incl. `*_shadow.csv`) | final | `python -m dfl.exp E9` (`--variant cifar`, `--variant shadow`) |
| E10 (a) 1.5B headline with early stopping | `e10hv_ppl.png`, `e10hv_comm.png`, `e10hv_summary.csv` | final | `python -m dfl.exp E10 --variant headline_es` |
| E10 (a) Dolly-15k 0.5B sweep and 50-round 1.5B headline | `e10s_*.png`, `e10h_*.png` | superseded for perplexity (over-trains, Section 8); byte counts stand | `python -m dfl.exp E10 --variant sweep_0.5b` (`--variant headline_1.5b`) |
| E10 (b) flat-adapter grid | `e10flat_fedlora.png`, `e10flat_summary.csv` | final | `python -m dfl.fedlora.run_flat --grid experiments/e10/flat_grid.yaml`, then `python analysis/e10.py flat` |
| E10 (b) deployed FedLoRA gate | `e10dep_deployment.csv` | final (adapter bit-identical to emulation) | `python -m dfl.exp E10 --variant deploy` |
| E11 emulated and deployed FedBuff | `e11_async_vs_sync.png`, `e11_deploy.png`, `e11_*summary.csv` | final | `python -m dfl.exp E11` (`--variant deploy`) |
| E12 unlearning and its sweep | `e12_unlearning.png`, `e12_summary.csv`, `e12_variants.*` | final (exact = retrain in 21 of 21 runs) | `python -m dfl.exp E12` |
| E13 compression, MNIST table | `mnist_e13_*` | final | `python -m dfl.exp E13 --variant mnist` |
| E13 compression, CIFAR-10 uplink and CHOCO-gossip | `e13_compression.png`, `e13_ratio.png`, `e13_cgossip_*` | final | `python -m dfl.exp E13` (`--variant gossip`) |
| E14 gossip and SWIM | `e14_*.png`, `e14_*.csv` | final | `python -m dfl.exp E14` (`--variant churn`, `swim`, `crash`) |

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
is known), so a node rejoining after a partition cannot win votes against a healthy leader. It can
still cost one election: its term grew while it was cut off, and its reply to the leader's next
heartbeat carries that term, which makes the leader step down (pre-vote would prevent this; a
liveness cost, never a safety one). A new leader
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
largest gap to centralized training is 1.1 points (two-class), so most method differences sit inside
the seed spread. With N = 5 and every client selected every round, non-IID effects are barely
visible, and K never exercises partial participation (it only matters once clients drop out or
straggle, E4). The "95% of centralized" target is met trivially by every split. We therefore reran
E1–E4 on CIFAR-10 (N = 100, cohort 20 per round, K = 14, GroupNorm CNN; E4 uses N = 50) and E1 on
FEMNIST (natural writer split), where the effects are visible:

* **E1** (![](../figures/cifar_e1_accuracy.png)): centralized 78.6%; FedAvg IID 76.6%, Dirichlet
  α = 1.0 / 0.5 / 0.1: 74.9 / 73.9 / 68.9%, two classes per client 65.1%. Skew now costs up to
  13.5 points, and only IID stays within 95% of centralized. FEMNIST
  (![](../figures/femnist_e1_accuracy.png)): IID 85.9%, the natural writer split 82.0%,
  centralized 85.3%; real feature skew costs 4 points.
* **E2** (![](../figures/cifar_e2_weighting_fedprox.png)): weighting and FedProx still make no
  difference beyond the seed spread: 66.6–67.3% under α = 0.1, 75.6–76.4% under quantity skew;
  unweighted FedProx with μ = 0.1 is lowest in both (−0.6 points).
* **E3** (![](../figures/cifar_e3_local_epochs.png)): more local epochs still buy communication.
  On IID data, 70% takes 127 rounds (3.8 GB) at E = 1 and 32 rounds (0.96 GB) at E = 10. Under
  α = 0.5 the saving shrinks (168 → 52 rounds) and costs 3× the computation (516 vs 168 epochs of
  local work). Final accuracy peaks at E = 2 (75.9% IID, 73.7% α = 0.5) and falls slightly for
  larger E: client drift.
* **E4** (![](../figures/cifar_e4_stragglers.png)): with K = 10 or 14 of a cohort of 20, 3× and
  5× stragglers and 10% crashes cost at most 1 point and every round commits. At K = 18 the
  margin is gone: with 5× stragglers 230 rounds abort, the simulated run takes 555 s instead of
  116 s, only 86–93 of 100 rounds commit and one seed in three stalls. As on MNIST, safety is
  never violated.

The MNIST numbers below stay as the specification baseline.

**E1: FedAvg against a centralized baseline, IID and non-IID** (![](../figures/e1_accuracy.png)).
Centralized training reaches 99.31%. FedAvg matches it on IID data (99.26%) and loses little
under moderate label skew (Dirichlet α = 1.0 / 0.5: 99.25 / 99.20%); the cost appears only at
strong skew (α = 0.1: 98.93%, one seed 98.67%) and with two classes per client (98.17%). Bytes per
round are exactly 2 · P · 4 B · |S| = 66.5 MB, as predicted.

**E2: sample weighting and FedProx** (![](../figures/e2_weighting_fedprox.png)). Under quantity
skew, label skew (α = 0.1) and two-class splits, weighting by n_k vs uniform changes final
accuracy by under 0.1 points. FedProx (Li et al. 2020) with μ = 0.01 stays within 0.3 points of FedAvg over the last five rounds; μ = 0.1 is worse everywhere
(−0.7 points under two-class skew) because it holds clients too close to a global model that is
itself far from their optimum.

**E3: local epochs trade computation for communication** (![](../figures/e3_local_epochs.png)).
On IID data, reaching 99% takes 6.3 rounds (421 MB) at E = 1 but 2 rounds (133 MB) at E = 10:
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
gets by default), so a rerun on other hardware must keep both matched. Rerun on the merged code with the fixes of
Section 5 (SLURM CPU nodes, 18 November): still bit-identical for all 3 seeds (final accuracy
99.34 / 99.29 / 99.26%). `python -m dfl.exp E0` stays as the regression check.

## 5. Fault tolerance (E5 and the chaos engine)

**E5: kill the leader in every phase** (![](../figures/e5_failover.png)). Measured on the merged
code with every fix below (3 replicas on SLURM CPU nodes, 18 November). There are eight injection
points, two of them SecAgg-only (`keys`, `unmasking`): before/after opening, during SecAgg key
exchange, while collecting, after the deadline, during unmasking, after aggregating, after
committing. For each point and each mode (plain, SecAgg), 5 trials, plus 5 no-fault reference
runs per mode: **all 80 runs pass C1–C9**. A new leader is elected in 1.1–1.7 s (median per
point) and the next round commits 1.7–6.2 s after the crash: about 2 s when the crash lands
mid-round (collecting, after the deadline, unmasking, after aggregating), about 6 s when it lands
between rounds and the new leader first waits for the clients to re-join. The failover time
reflects the configured 1–2 s election timeout (a Python coordinator can stall), not a limit of
Raft. In 30 of 30 plain and 30 of 40 SecAgg fault runs the final model is bit-identical to
the no-fault run with the same seed: the new leader resumes the round from the log and recomputes
the same aggregate (C3), and plain mode never loses a round. The 10 exceptions are SecAgg kills
during `after_open` and `keys`: key material exchanged with the dead leader cannot be trusted, so
the round aborts and reopens (by design; re-keying on takeover was not built). That is safe but
shifts the round ids, which seed the training randomness.

A failpoint is now itself a Raft entry: before exiting, the leader proposes a `ChaosMark` and waits
for it to commit, so every replica knows the point has fired and no later leader fires it again
(this replaced a marker file in a shared directory, which does not exist across machines). Every
point, armed or not, also emits a `phase` event that chaos scenarios can wait on.

**Raft torture harness.** An in-process simulator with deterministic seeds drops, duplicates,
delays and reorders messages, partitions the cluster, and crashes and restarts nodes, with a
fault profile drawn per seed (including a leader-killer profile and one-entry batches). It checks
election safety, log matching, leader completeness and state-machine safety after every event;
log matching used to be checked only at the end of a run and is now checked incrementally after
every flush (fix B9). On the merged code with every fix, **10,000 seeds with 3 replicas and 2,000
with 5 all pass** (`python -m dfl.exp RAFT`, 18 November). Five planted bugs are
each caught within a few hundred seeds: voting twice in
a term, voting for a candidate with a stale log, committing an old-term entry by counting replicas
(the Figure 8 bug), a follower committing past the entries it verified, and truncating a log on
every AppendEntries. Half the seeds run with CheckQuorum off, because the leader churn it damps is
what exposes some of these bugs. The simulator's election timeouts (150–300 ms) are shorter than
the deployment's (1–2 s).

**Correctness fixes from a code audit.** An audit of the first E5 and Raft runs found bugs that
none of them had triggered. All are fixed, have unit tests, and are exercised by the E5, Raft and
chaos runs reported in this section:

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
clients default to the CPU. (B8 was a packaging fix.) The `deploy-mode` branch's CheckQuorum and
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
the run as it happens or replay a finished one. This replaced the `deploy-mode` branch's fault proxy and
dashboard at the merge.

**Multi-node deployment.** The same plan / agent / proxy path runs on one machine
(`python -m dfl.deploy.local`, optionally `--hosts 3` loopback hosts) or across machines: on SLURM,
`scripts/slurm/deploy.sbatch` writes a plan (roles and ports per node), starts one agent per node,
plays the scenario from the first node, and at the end pushes every node-local state directory to
the shared file system and merges it into the usual run layout for the checkers
(`python -m dfl.deploy.collect push` / `merge`). A few LAN machines use the same agents through
`python -m dfl.deploy.lan`. A Docker image and compose file (`deploy/docker/`) run the same agents
in containers as an optional extra, Linux with root only. Every deployed result in this report
(E0, E5, E11, the chaos scenarios and the integration run below) ran through this path on 1–5
SLURM CPU nodes, each process with a node-local state directory.

**Chaos scenarios and the 200-round integration run.** The four chaos scenarios of
`python -m dfl.exp E5 --variant chaos` (leader kills, partitions, slow and lossy links, client
crashes) pass every checker. The integration run puts everything together: CIFAR-10, 200 rounds,
SecAgg+ on every round, 3 replicas, 2 blob nodes and clients on 5 nodes, under a mixed scenario
that repeats leader kills, partitions and client crashes over the whole run. It completes with
**all checkers green**: 24 leader terms with one leader each (C1), 3,995 accepted updates each
counted once (C2), all 200 committed aggregates recomputed bit for bit (C3), 43,862 SecAgg+ share
reveals checked (C7) and 200 unmask requests checked (C9).

**Inside the integration run** (![](../figures/sys_integration.png), `sys_summary.csv`,
`sys_faults.csv`; `python analysis/systems.py`, which reads only the run's event, chaos and metrics
logs and the replicas' Raft logs). 200 rounds took 20 minutes, with 11 leader faults, 10 follower
pauses, 27 client kills and four 2-minute uplink squeezes:

* **The control plane stays small.** Each replica's Raft log holds 627 kB for all 200 rounds,
  3.1 kB per round, while a round moves 30 MB of model and update tensors through the blob store.
  Client–coordinator control traffic (round events, SecAgg+ keys and shares, submissions) is 68 kB
  per round, 0.23% of the data. Keeping tensors out of the log is what lets every replica keep its
  whole log without snapshots (Section 2).
* **Where a round's time goes.** A clean round takes 2.9 s (median; p95 4.1 s): SecAgg+ key
  exchange 1.3 s, local training and upload 1.1 s, survivor commit + unmasking + aggregation 0.47 s,
  the Raft commit of the result 0.05 s. On this small model the privacy protocol's coordination,
  not training, is the largest phase. The uplink squeeze (100 Mbit/s, 40 ms delay) raises the round
  to 3.8 s.
* **What a leader fault costs.** A new leader is elected 1.1–1.6 s after a leader kill or
  partition (median 1.3 s), as the 1–2 s election timeout predicts. The one exception, 7.4 s, is a
  leader killed while a follower was paused: no majority existed until the pause ended, and Raft
  correctly waited. A leader kill on its own costs 2.6–3 s to the next commit (3 of the 6 kills),
  because its clients see the connection drop and re-join at once; the other 3 kills coincided with
  a follower pause or a partition and cost 8–22 s (one new leader stepped down again by CheckQuorum
  when it could not reach a majority). A partitioned leader costs 8–17 s: its clients notice only
  after two missed heartbeats (`leader_misses`, Section 5 gap 4), and the new leader waits up to
  12 s (2 × the dead-client timeout) for the previous round's contributors before it reopens
  (gap 2). The 3 aborted rounds are the 3 leader changes that landed during SecAgg+ key exchange
  (re-keying is not built, as in E5).
* **The cost of no pre-vote, measured.** 7 of the 23 leader changes followed no leader fault: in
  7 of the 10 follower pauses, the frozen follower's election timer fired on resume, it started an
  election with a higher term, and that term deposed a healthy leader. Each cost 1.1–1.8 s without
  a leader and never safety. Pre-vote (Raft thesis §9.6) would have removed all 7. The term reached 56 for 24
  leaders, because split votes after a fault take extra terms.
* **Client crashes are nearly free.** Of the 13 rounds that took longer than 8 s, 5 had a leader
  fault and 8 had a client die *during* SecAgg+ key exchange or unmasking, where the leader waits
  out a timeout for that client's message. A crash anywhere else adds 0.5 s to the median round.

**The WS0 gate: 50 rounds under a mixed scenario** (3 leader kills in different phases, a leader
partition and heal, a 2 s ± 0.5 s client link, a 4 Mbit/s client link, a permanent client crash).
On the `deploy-mode` branch, with its fault proxy, every checker was green and two independent runs
agreed on the final model hash (C10). **On the merged code with our chaos engine, C1–C9 are green
in every run but C10 fails in all four pairs we ran**, each time for a different reason:

| Pair | Scenario | Runs diverge at | Cause |
|---|---|---|---|
| 1 | `mixed` | round 14 (partition) | a real bug: clients kept streaming to the partitioned leader and never re-joined the new one (fixed: gap 4 below) |
| 2 | `mixed`, 20 s deadline | round 4 | an update arrived just before the deadline in one run and just after it in the other |
| 3 | `mixed` | round 4 | the 2 s ± 0.5 s link put one client on the deadline boundary |
| 4 | `mixed_failover` (no link faults, 60 s deadline) | round 15 | after the heal, a client re-joined the new leader in time for round 15 in one run only |

Pairs 2–4 are not bugs: C10 compares two runs and holds only while both see the same membership
in every round. A deadline or a re-join that lands on different sides of a round boundary changes
who contributes, so the aggregates (and the training randomness after them) differ; each run on
its own is correct. Making C10 hold under partitions would need a new leader to wait for every
previous contributor to re-join before reopening, trading liveness for reproducibility. We kept
the current behaviour and state the scope: **C10 holds for runs with identical round membership
(E0, E5 plain mode), not across runs with timing faults.**

The chaos runs found four liveness gaps that unit tests had not, each fixed and kept as a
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
4. *Streaming to a partitioned leader.* A client's update stream to a leader that had been
   partitioned away stayed open: the old leader could no longer commit, and the client never
   looked for the new one. Fix: the client's heartbeat doubles as a leader failure detector; after
   two missed or rejected heartbeats (`leader_misses`) it cancels the stream and re-joins the
   current leader.

On the `deploy-mode` branch, before fixes 1–3, two runs of the mixed scenario diverged at round 20
(two aborted rounds); after them, zero aborted rounds and identical models. All four fixes are in
the merged code.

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

**E7: what SecAgg costs** (![](../figures/e7_secagg_cost.png)). Classic SecAgg (complete graph),
SecAgg+ (k = 2⌈log₂ n⌉ neighbours, threshold t = ⌈k/2⌉ + 1) and an unmasked plain sum, for a
vector of d = 100,000 values, n = 10 to 1000 (classic stops at n = 200, where its server cost
already reaches seconds), in one process without a network so that only the protocol is measured.
The log-log slopes against n are the result:

* **Per-client CPU**: classic slope 1.04 (5 ms at n = 10, 107 ms at n = 200); SecAgg+ slope 0.20
  (4 ms at n = 10, 10 ms at n = 1000), i.e. logarithmic.
* **Per-client protocol traffic** (keys, shares; the masked vector itself is the same 400 kB for
  all three): classic slope 1.02 (4.6 kB → 97 kB at n = 200); SecAgg+ slope 0.19 (4.1 kB →
  9.9 kB at n = 1000), about 2.5% on top of the masked vector at n = 1000.
* **Server** (sum + unmask, no dropouts): classic 3.2 s at n = 200; SecAgg+ 0.055 s at n = 200
  and 0.30 s at n = 1000; plain 0.03 s at n = 1000. Dropouts cost the server the most, because
  each dropped client's masks must be regenerated from its reconstructed key: at n = 200 and 20%
  dropout, classic takes 4.9 s and SecAgg+ 0.18 s.

SecAgg+ buys this by tolerating fewer dropouts: a dropped client's masks can be removed only if
at least t of its k neighbours survive, and every neighbourhood must pass. Abort rate per round
(50 rounds of random dropouts per cell, d = 10,000):

| dropout | n = 50 (k = 12) | 100 (14) | 200 (16) | 500 (18) | 1000 (20) |
|---|---|---|---|---|---|
| 10% | 0% | 0% | 0% | 0% | 0% |
| 20% | 0% | 8% | 10% | 20% | 20% |
| 30% | 50% | 64% | 82% | 98% | 100% |

With 30% dropout the *average* neighbourhood keeps 0.7k > t survivors, but with n neighbourhoods
per round the worst one falls below t almost surely as n grows. Classic SecAgg (one threshold over
the whole group) did not abort in any of our runs (n ≤ 200 at up to 20% dropout, n ≤ 40 at 30%). SecAgg+ is therefore the right choice up to about
10% dropout; beyond that, k or t must change, which trades cost or security for liveness. Groups
of g (rather than one group of the whole cohort) bound classic SecAgg's cost the same way, at a
robustness price (Section 7).

**E9: what an honest-but-curious server sees.** The Inverting Gradients attack of Geiping et al.
(2020) (cosine loss + TV prior; cf. Zhu et al. 2019) on one FedSGD update of the McMahan CNN
(![](../figures/e9_inversion.png)):

| what the server sees | PSNR | SSIM |
|---|---|---|
| one client's update, 1 image | 33.7 dB | 0.93 |
| one client's update, batch of 4 | 36.2 dB | 0.93 |
| clipped + noise, m = 10⁻³ | 29.7 dB | 0.89 |
| clipped + noise, m = 10⁻² | 16.7 dB | 0.61 |
| one client's distributed-DP share (σ = 1, K = 14) | 10.2 dB | 0.01 |
| SecAgg sum of 20 single-image updates | 29.3 dB | 0.86 |

Plain updates give the digit back almost exactly. A client's distributed-DP noise share destroys
the reconstruction. The SecAgg row is a caveat worth stating plainly: at one SGD step from
initialization, with all labels known, the *sum* of 20 single-image updates still inverts to
recognizable digits. SecAgg hides who contributed what, not what the batch contained. Real FedAvg
rounds (many local steps on many images) are far harder to invert, but the protection that holds
in the worst case is DP.

**E9: what privacy costs in accuracy** (![](../figures/e9_accuracy_vs_epsilon.png),
![](../figures/cifar_e9_accuracy_vs_epsilon.png)). Client-level DP-FedAvg (McMahan et al. 2018)
with central vs distributed noise, 20 / 100 / 500 clients per round out of 1000, σ from 0.3 to
2.0, ε at δ = 10⁻⁵ from the Opacus RDP accountant (Mironov 2017), 3 seeds per point, on MNIST and
CIFAR-10. Distributed noise is sized for K = 0.7 × cohort survivors, so with no dropouts the
realized noise is √(cohort / K) ≈ 1.2× the central noise (1.43× the variance) for the same ε:
that is the price of tolerating dropouts without weakening ε, and it must be stated next to any
central-vs-distributed gap.

* **Cohort size decides what DP costs.** Noise is added once per round to a sum over the cohort,
  so a larger cohort dilutes it. With 100 clients per round, MNIST keeps 96.7% at ε = 5.7 (σ = 1.2)
  and 95.7% at ε = 2.6 (no DP: 97.7%); with 20 per round the same σ drops it to 53% (ε = 1.2) and
  σ = 2 (ε = 0.46) does not train at all. With 500 per round accuracy is unaffected (97.2% at
  σ = 2), but sampling half the population each round makes ε large (15 at σ = 2).
* **CIFAR-10 pays more.** With 100 per round: 56.7% without DP, 47.6% at ε = 6.9, 42.3% at ε = 3.2;
  with 20 per round, 30% at ε = 3.6.
* **Distributed noise costs a little more than central**, as predicted by the 1.2× noise above:
  at 100 per round and σ = 2, 94.9 vs 95.7% (MNIST) and 39.1 vs 42.3% (CIFAR-10).
* **Membership inference finds nothing to measure, even without DP.** The loss-threshold attack
  gives AUC 0.44–0.49 on MNIST and 0.47–0.52 on CIFAR-10 (per sample and per client); a shadow-model attack (Shokri et al.
  2017, 4 shadow models per dataset; `figures/*e9_shadow.csv`) gives 0.47–0.48 and 0.49–0.51, for
  every cohort, mode and σ, with and without DP. Each sample is a tiny fraction of an aggregate
  over many clients and the models are not overfit, so sample-level membership leaks at chance
  level and DP's protection cannot be shown this way here. (MNIST sits slightly below 0.5 because
  the non-members come from the test set, which is slightly easier than the training set.) The
  measurable protection is against gradient inversion (above) and against a client's
  canaries (E12, MIA AUC 0.79 before unlearning).

## 7. Robustness (E6, E8)

**E8: which defense survives which attack.** 20 clients, Dirichlet(0.5), 20 rounds; attacks:
label flip, sign flip (×4), backdoor (pixel trigger, boosted ×3; Bagdasaryan et al. 2020), ALIE
(Baruch et al. 2019), and an adaptive backdoor
scaled to the benign median norm; defenses: coordinate median and trimmed mean (Yin et al. 2018),
Krum and Multi-Krum (Blanchard et al. 2017), norm clipping, FLTrust (Cao et al. 2021)
(![](../figures/e8_asr.png), ![](../figures/e8_accuracy.png); CIFAR-10:
![](../figures/cifar_e8_asr.png), ![](../figures/cifar_e8_accuracy.png)). 3 seeds, 10/20/30%
attackers, plus ALIE with z = 1 and z = 2 at 20%: 378 runs per dataset. FLTrust's 100-sample root
set is carved out of the held-out test data (and removed from evaluation), so it cannot overlap
client shards. Backdoor attack success (ASR, MNIST / CIFAR-10):

| attackers | FedAvg | median | trimmed | Krum | Multi-Krum | norm clip | FLTrust |
|---|---|---|---|---|---|---|---|
| backdoor 10% | 99 / 95% | 0.4 / 70% | 0.4 / 75% | 1.1 / 0.5% | 0.3 / 3% | 42 / 89% | 1.3 / 87% |
| backdoor 20% | 100 / 98% | 1.4 / 94% | 2.0 / 95% | 0.9 / 6% | 0.3 / 4% | 99 / 96% | 36 / 95% |
| backdoor 30% | 100 / 98% | 16 / 97% | 43 / 97% | 1.3 / 6% | 0.3 / 3% | 100 / 98% | 83 / 97% |
| adaptive 10% | 37 / 88% | 0.4 / 68% | 0.4 / 72% | 0.9 / 3% | 43 / 73% | 40 / 89% | 1.4 / 86% |
| adaptive 20% | 98 / 95% | 1.5 / 93% | 1.7 / 94% | 1.1 / 18% | 100 / 93% | 99 / 96% | 36 / 95% |

* Undefended FedAvg collapses under sign flip (MNIST 64.5% at 10% attackers, chance level from
  20%; CIFAR-10 53% / 17% / 10%), and a backdoor reaches **99–100% attack success while clean
  accuracy stays at 98.7%**, the reason backdoors are dangerous.
* Label flipping is the weakest attack. On MNIST it hurts undefended FedAvg only at 30% attackers
  (67.7%, one seed 24.7%), and every robust rule keeps 98%. On CIFAR-10 it costs FedAvg 1–7 points
  (63.5 / 62.1 / 57.4% at 10 / 20 / 30%), and no robust rule does better, because each starts lower
  on this non-IID data (with no attacker: median 61.2%, Multi-Krum 56.8%, FLTrust 59.2%).
* **On MNIST**, coordinate median and trimmed mean stop the backdoor at 10–20% attackers and leak
  at 30% (16% and 43% ASR). Multi-Krum stops the plain backdoor but the adaptive attacker
  (scaled to the benign median norm) breaks it. Norm clipping does not stop the backdoor (a
  backdoor does not need a large update), and FLTrust leaks from 20% (36%, 83% at 30%).
* **On CIFAR-10 only Krum and Multi-Krum stop the backdoor**; median, trimmed mean, norm clipping
  and FLTrust all let it through (68–98%). With a harder task and Dirichlet(0.5) data, benign
  updates disagree so much that the poisoned coordinates sit inside the benign spread.
* Krum's protection is paid in clean accuracy, because it keeps one client's update and that
  client's data is skewed: 91.0 vs 98.7% on MNIST and 32.8 vs 64.7% on CIFAR-10 with no attacker
  (Multi-Krum: 97.8% and 56.8%). Krum's guarantee needs n > 2f + 2 inputs; each round logs
  `krum_guarantee` (false when it does not hold).
* ALIE with the paper's z (≈ 0.13 here) does nothing on MNIST, and neither do z = 1 or 2. On
  CIFAR-10 it bites, and it hurts the robust rules more than FedAvg: at 30% attackers FedAvg keeps
  59.2% but median 41.9%, trimmed mean 45.4%, Krum and Multi-Krum 32%; at 20% with z = 1,
  Multi-Krum falls to 38.8%. ALIE is built to sit where robust rules look for the benign centre.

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
and `analysis/e6.py` plots the measured poisoned fraction beside the ASR.

**E6 on CIFAR-10** (![](../figures/cifar_e6_group_size.png)): N = 100, cohort 50 (so 10 groups
even at g = 5), g ∈ {1, 2, 5, 10, 25}, f ∈ {0.1, 0.2}, 3 seeds. The measured poisoned-group fraction
matches 1 − (1 − f)^g to within 2 points everywhere (e.g. 0.68 vs 0.67 at f = 0.2, g = 5). As in
E8 on CIFAR-10, median and trimmed mean do not stop this backdoor even without grouping (ASR 72%
and 87% at g = 1, f = 0.1), so grouping can only make them worse (94% and 96% at g = 5). Krum is
the one rule that resists at g = 1–2 (ASR 3–10%), and it loses exactly as predicted once most
groups are poisoned: at f = 0.2, ASR 8% at g = 2 (36% of groups poisoned), 84% at g = 5 (67%),
96% at g = 10. Its clean-accuracy cost shrinks with g (31–34% at g = 1, 58–59% at g = 5, against 66%
for FedAvg), because it then picks a group mean rather than one skewed client. The trade-off of
the MNIST result holds with a non-degenerate design: **every step of privacy (larger g) is paid in
robustness**.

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
centralized LoRA reference; then a 1.5B headline (one category per client, 3 seeds). Metrics:
perplexity (mean and worst category), ROUGE-L, bytes per round.

**The 1.5B headline, with early stopping** (`python -m dfl.exp E10 --variant headline_es`;
![](../figures/e10hv_ppl.png), ![](../figures/e10hv_comm.png), `e10hv_summary.csv`). Our first
headline ran 50 rounds and over-trained (below), so we reran it on 20 rounds with model selection
done properly: 100 examples per category are carved out of the training data as a validation
split, every round is evaluated, and the reported number is the **test** perplexity at the round
with the best **validation** perplexity. Mean over 3 seeds; the base model scores 5.82 (worst
category 11.0):

| rule | test perplexity (worst category) | best round | MB up / down per round | GB over the run |
|---|---|---|---|---|
| full fine-tuning | 5.54 (10.73) | 6.7 | 24,699 / 24,699 | 988 |
| naive LoRA | 5.56 (10.78) | 7.7 | 295 / 295 | 11.8 |
| FLoRA | 5.58 (10.83) | 6.7 | 295 / 2,363 | 53.2 |
| FFA-LoRA | 5.59 (10.85) | 7.0 | 165 / 165 | 6.6 |
| centralized LoRA (IID) | 5.76 (11.17) | 1.0 | – | – |

* **Every federated rule helps, and they end within 0.05 of each other.** All four beat the base
  model by 4–5% on the mean and on the worst category. Naive LoRA comes within 0.02 of full
  fine-tuning while uploading 1/84 of the bytes; its aggregation error is small
  (‖Σ w BA − (Σ w B)(Σ w A)‖ / ‖Σ w BA‖ ≈ 0.6%), which is why the inexact rule loses little.
* **Bytes decide.** FFA-LoRA sends 56% of naive LoRA's upload for +0.03 perplexity. FLoRA is exact
  but its download is 8× its upload, because the stacked adapter grows with the cohort, and it
  buys nothing here. Full fine-tuning moves 24.7 GB per client per direction per round: 84× naive
  LoRA and 150× FFA. On 0.5B the ratios are the same (78 MB, 141 MB, 7.9 GB).
* **The centralized reference is not an upper bound.** It runs local_steps × cohort steps per
  round with a persistent optimizer, so its best validation round is round 1 and it over-trains
  from there (8.0 at round 20). The federated rules flatten out around round 7 and drift up only
  slowly (5.68–5.72 at round 20, still below the base).

*The first headline, for the record.* With 50 rounds (`e10h_*`), held-out perplexity fell for every
federated rule until the first evaluation (round 9: about −4.5%) and then rose: by round 49 all
rules were 10–18% *above* the base model, the small per-category Dolly shards memorized at 20
local steps per round. Its round-49 order (FLoRA 6.37, FFA 6.40, naive 6.56, full 6.77) was the order in
which the rules over-train, not a quality ranking, which is why we reran with a validation split.
The 0.5B sweep (`e10s_*`, 30 rounds, one seed) put all four rules at 7.29–7.39 and FLoRA with
mixed client ranks at 7.53, with Dirichlet(0.5) and one-category splits in the same order.

**(b) Deployable flat adapters on 6 text domains** (from the `deploy-mode` branch: `dfl.workloads`,
`dfl.fedlora.lora`, `dfl.fedlora.textdomains`; settings under `fedlora.deploy.*`).
Qwen2.5-0.5B-Instruct, LoRA on the attention projections, 6 clients each holding one text
domain (math word problems, Python code, PubMed abstracts, Wikipedia, chat dialogue, news), so
the data is strongly non-IID. The grid (naive / FFA / FLoRA / full / local-only at rank 8, naive and
FFA also at ranks 4 and 16; 2 seeds, 18 runs) runs in one process:
`python -m dfl.fedlora.run_flat --grid experiments/e10/flat_grid.yaml`, then
`python analysis/e10.py flat` (![](../figures/e10flat_fedlora.png)). Mean held-out perplexity
over the 6 domains, from 11.08 before training:

| rule (rank) | perplexity | MB per round | s per round |
|---|---|---|---|
| naive (4 / 8 / 16) | 8.82 / 8.71 / 8.67 | 26 / 52 / 104 | 5–7 |
| FFA (4 / 8 / 16) | 9.49 / 9.14 / 8.86 | 9 / 19 / 38 | 5–6 |
| FLoRA (8) | 8.85 | 182 | 5.3 |
| full fine-tuning | 8.89 | 23,714 | 58 |
| local only (8) | 8.84 on its own domain, 12.62 on the others | 0 | 5.8 |

Here the federated adapters do help: every rule beats the base model by 20–22% (FFA at rank 4:
14%), and the
federation is what makes a client's model work on the *other* five domains (local-only training
is as good on its own domain but 14% worse than the base on the rest). FFA needs a higher rank
for the same perplexity, since it trains only B, but even at rank 16 it sends a third of naive
LoRA's bytes at rank 8. Full fine-tuning is no better and costs 450× the bytes of naive LoRA at
rank 8 and 10× the time per round.

**The E10 gate (setup b, deployed).** Rerun on the merged code (19 November) with
`python -m dfl.exp E10 --variant deploy`, which runs the deployment and then its emulated twin;
`analysis/e10.py deployed` compares them.
20 FFA-LoRA rounds ran through the 3-replica Raft control plane and the blob
store with 4 client processes sharing one 8 GB GPU (each client trains in a short-lived process
under a GPU lock, so an idle client holds no GPU memory). Every checker passes, mean held-out
perplexity over the 4 domains falls from 9.87 to 7.95, and **the deployed adapter is bit-identical
to the emulated one** (same SHA-256): E0's guarantee holds for LLM fine-tuning too. Every checker
passes (C1–C6, C10: one term, 80 accepted updates, 20 rounds recomputed bit for bit, 3 replicas
agreeing on all 20 model hashes). Demo act 6 runs the same path in 2 rounds, all checkers green.

## 9. Beyond the plan: async, unlearning, compression, gossip

**E11: async FedBuff vs sync FedAvg** (Nguyen et al. 2022) (![](../figures/e11_async_vs_sync.png)).
The emulated FedBuff is like-for-like with the synchronous federation (the configured aggregator
with sample weights, the same `sim.*` fault model, DP transforms and metrics), and the deployed
one applies the staleness discount on the leader, from each update's logged `base_round`, so every
replica recomputes the same discounted aggregate and a client cannot skip its discount. 20
clients, 8 of them 2–5× slower, the same budget of about 600 client updates, 3 seeds:

| | sync | sync, over-selection (13 picked, 10 kept) | FedBuff, buffer 10 | FedBuff, buffer 5 |
|---|---|---|---|---|
| clean: time to 98% (simulated) | 33 s | 26 s | 17 s | 11 s |
| faulty: time to 98% | 177 s | 56 s | 17 s | 13 s |
| faulty: rounds aborted | 5.7 | 77 | 0 | 0 |

Final accuracy is the same everywhere (99.0–99.2%). With crashes and slow links (`faulty`), sync
FedAvg spends rounds waiting for deadlines and aborts some, over-selection pays with many aborted
rounds, and FedBuff does not notice: **10× faster than sync to the same accuracy**. Updates arrive
with staleness mostly 0–2 and are scaled by 1/√(1 + τ). With central DP both lose points (sync
96.8%, FedBuff 95.6%); FedBuff likely loses more because it takes as many server steps with
smaller buffers, so the same noise is added more often relative to the signal.

FedBuff also runs in the deployment: every live client trains continuously on the newest model,
a round closes as soon as its buffer is full, and later arrivals are told to resubmit to the next
round, so the log never holds an input the aggregate missed (C3). With 10 client processes on the
SLURM cluster, 4 of them 2–5× slower, and the same 150 client updates, **async reaches 97% in
14 s against 36 s for sync and 98% in 23 s against 63 s** (final 98.5 vs 98.2%, whole run 36 s vs
76 s; ![](../figures/e11_deploy.png)), with every checker green, including the C3 recompute of
the discounted aggregates. One design detail mattered: the staleness discount must scale the
*update*, not its aggregation weight. Our first version put it in the weight, and the weighted
average divided it back out whenever the whole buffer was stale, which made accuracy oscillate by
±3%. FedBuff is plain mode only: SecAgg needs a synchronous cohort, which the configuration
validator enforces.

**E12: unlearning a client** (![](../figures/e12_unlearning.png)). The client to forget holds
canaries (noise images with random labels) and joins at round 10 of 30. Membership inference on
its canaries gives AUC **0.79** before unlearning (3 seeds, merged code). Afterwards:

| | MIA AUC | test acc. | client compute vs retrain |
|---|---|---|---|
| full retrain | 0.52 | 99.25% | 1.00 |
| exact rollback | 0.52 | 99.25% | 0.67 |
| FedEraser | 0.52 | 99.16% | 0.17 |

Exact unlearning rolls back to the checkpoint before the client's first round and re-executes
the remaining rounds without it. Because all randomness is keyed by (seed, client, round), this
**reproduces full retraining bit for bit in 3 of 3 seeds**, at two thirds of the cost. FedEraser
replays stored updates with calibrated directions (FedEraser, Liu et al. 2021) at a sixth of the
cost and forgets just as well
here, at a 0.09-point accuracy cost.

The sweep (`python -m dfl.exp E12`, ![](../figures/e12_variants.png), `e12_variants.csv`; one
axis at a time around join 10, E = 2, Δt = 2; 3 seeds each) shows what sets each cost. **Exact
rollback equals full retraining bit for bit in every one of the 21 runs.**

* *Join round*: exact rollback re-executes only the rounds after the join, so its cost falls from
  0.83 of a retrain (join 5) to 0.33 (join 20). The canaries are memorized less when they are seen
  for fewer rounds (MIA AUC 0.80 at join 5, 0.67 at join 20).
* *Local epochs*: memorization grows with local work (MIA AUC 0.69 at E = 1, 0.89 at E = 4), and
  every method still forgets down to 0.51–0.53.
* *FedEraser's interval Δt*: storing every round (Δt = 1) costs 0.33 of a retrain and 91 MB of
  stored updates; every 4th round costs 0.08 and 23 MB, with the same MIA AUC (0.52) and at most
  0.1 points of accuracy.

**E13: update compression (WS7)** (![](../figures/e13_compression.png)). Two settings share one
compressor module: the FL uplink (clients compress their upload) and the model exchange of
CHOCO-gossip (Koloskova et al. 2019), with top-k and rand-k sparsification, QSGD (Alistarh et al.
2017), 8-bit and scaled sign, each optionally with error feedback (Stich et al. 2018).
Our compressor counts bytes honestly (top-k sends a d-bit mask when that is smaller than int32
indices; QSGD sends one norm per 512-coordinate bucket and uses s = 2^bits − 1 levels) and
compresses the upload after the DP transforms (clip, weight, noise). Three settings, 3 seeds each.

*MNIST uplink* (`mnist_e13_*`; McMahan CNN, 10 clients, 5 per round, Dirichlet(0.5), 30 rounds):

| uplink | MB per round | compression | final accuracy |
|---|---|---|---|
| float32 | 33.3 | 1× | 99.17% |
| 8-bit | 8.3 | 4× | 99.16% |
| QSGD, 4 bits | 5.3 | 6.3× | 99.16% |
| QSGD, 2 bits | 3.2 | 10.4× | 99.12% |
| top-10% + error feedback | 4.4 | 7.6× | 99.17% |
| top-1% + error feedback | 0.67 | 50× | 99.04% |
| top-1%, no error feedback | 0.67 | 50× | 99.00% |
| top-0.1% + error feedback | 0.067 | 500× | 98.67% |

On MNIST everything works: top-10% loses nothing at 7.6×, top-1% gives up 0.1 points for 50×.

*CIFAR-10 uplink* (![](../figures/e13_compression.png), ![](../figures/e13_ratio.png); N = 100,
cohort 20), where the task is hard enough to separate the compressors (float32: 73.9%):

* 8-bit QSGD (3.5×) and 4-bit QSGD (6.3×) lose nothing; top-10% with error feedback loses 0.5
  points at 7.6×; scaled sign with error feedback loses 0.5 points at 32× and reaches the target
  accuracy with the fewest bytes of all (65 MB against 1.45 GB uncompressed, 22× less).
* Top-1% with error feedback costs 4.8 points at 50× (69.2%), top-0.1% 15 points at 500×.
* **Error feedback helps biased compressors and hurts unbiased ones.** It is essential for top-k
  (top-1%: 69.2% with, 61.9% without; top-0.1%: 59.0 vs 44.6%) and helps sign (73.4 vs 72.2%),
  but it hurts the unbiased ones: rand-1% drops from 64.0 to 47.7% with it, and 2-bit QSGD from
  73.6 to 69.4%. An unbiased compressor's error is zero-mean noise; feeding it back adds variance
  instead of removing bias.

*CHOCO-gossip* (![](../figures/e13_cgossip_acc_vs_bytes.png); 16 nodes on a torus, 300 steps;
float32 64.9%): 8-bit QSGD is free (64.8% at 3.5×), top-10% costs 1 point at 7.6×, sign 1.6 points
at 32×, top-1% 2.6 points at 50×; rand-1% (55.3%) and top-0.1% (53.2%) fall off. The CHOCO step
size γ matters as much as the compressor: for top-1%, γ = 0.05 gives 62.2%, γ = 0.02 59.4%,
γ = 0.1 61.4% and γ = 0.2 56.3%, with consensus distance 6 at the best γ against 166 at γ = 0.2.

These compressors are plain mode only: top-k and QSGD break the dense fixed-point vectors SecAgg
masks, and the configuration validator rejects the combination.

**E14: gossip learning with SWIM membership (WS6)**: no coordinator at all. D-PSGD (Lian et al.
2017) and its asynchronous form AD-PSGD (Lian et al. 2018) over ring, torus, random-regular,
exponential and complete topologies with Metropolis weights, and SWIM (Das et al. 2002) for
membership and failure detection. CIFAR-10, Dirichlet(0.5), 300 gossip steps of 5 local steps,
3 seeds (![](../figures/e14_acc_vs_msgs.png), ![](../figures/e14_gap_vs_conv.png)):

* **The spectral gap predicts consensus, not much else.** Final consensus distance falls with the
  gap of the mixing matrix (n = 64: ring, gap 0.003, distance 6.1; torus 0.12, 0.11; exponential
  0.33, 0.018; complete 0). Accuracy of the mean model barely moves (64–66% for every topology up to
  n = 256) until the gap is tiny: the ring falls to 63.5% at n = 64 and 56.9% at n = 256, where it
  never reaches the target. The per-node models are where poor mixing shows (ring, n = 256: 49%).
* **The exponential graph is the sweet spot**: it matches the complete graph (66.2 vs 66.0% at
  n = 256) with 17× fewer messages and bytes per node (4,500 vs 76,500 messages over the run).
* **Asynchronous gossip** (AD-PSGD, n = 64) costs 1–3 points against synchronous (ring 62.4 vs
  63.5%, exponential 63.2 vs 65.9%) for the same number of messages.
* **Churn barely matters** with rewiring on (n = 64, `e14_churn.png`): up to 5% of the nodes
  leaving and 20% re-joining per step changes accuracy by at most 0.5 points, with or without a
  3-step detection delay.
* **Crashes** (3 of 16 nodes at step 15, `e14_crash.png`): every detection delay (0, 2, 4 steps,
  never) and both policies (keep mixing the dead node's stale model, or drop it after a timeout)
  end at 98.5–98.8% on MNIST; never detecting with stale mixing is the worst, by 0.35 points.

**SWIM** in a discrete-event simulator (16 to 256 members, 1 s protocol period, 5 seeds,
![](../figures/e14_swim_detect.png), ![](../figures/e14_swim_fp.png)): detection time is the
suspicion timeout plus about 2 s (4.5–5.3 s with a 3 s timeout, 7.5–8.2 s with 6 s), **independent
of group size**, and each member sends a constant 2 messages per second whatever N is. Every crash
under churn (2 and 10 crashes per minute) was detected. False deaths are zero up to 1% message
loss; at 5% loss a 3 s timeout gives 1–2 false deaths per member-hour and a 6 s timeout almost
none; at 20% loss and above SWIM breaks down (30–350 per member-hour), and the faster "detection"
there is false suspicion.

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
  server never sees data".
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
  (CheckQuorum and the Section 6 vote rule stop a returning node from winning votes, but its
  higher term still forces one election through its reply to the leader's next heartbeat, which
  pre-vote would avoid). SecAgg
  rounds whose leader dies during key exchange abort rather than re-key.
* **Cross-run reproducibility (C10) needs identical membership.** Two runs of the same scenario
  agree only if every round has the same contributors; timing faults (deadlines, re-joins after a
  partition) legitimately change that, so C10 fails across runs with such faults (Section 5).
* **E10 perplexity differences are small** (Section 8): the four rules end within 0.05 perplexity
  of each other on 3 seeds, so the ranking among them is not significant; the byte comparison is
  the robust result. The centralized LoRA reference trains far more per round than any client and
  over-trains after round 1, so it is not an upper bound. Our first, 50-round schedule over-trained
  every rule; the reported numbers use early stopping on a validation split.
* **Deployment hardware.** Deployment results ran on SLURM CPU nodes (1–5 nodes, separate
  processes per role, faults injected per link by userspace proxies) and, for E10, on one GPU
  server. Failover times reflect the 1–2 s election timeout. Timing results (E4, E11 emulation)
  are simulated; deployed timings come from a shared cluster and vary from run to run.
* **Models and data.** The CNNs are small and the LLM runs are short. Results on MNIST (E1–E4,
  E6, E8, E9, E12, E13) are reported next to CIFAR-10 (and FEMNIST for E1) wherever the two
  differ; robustness results in particular do not transfer from MNIST (E8: median and trimmed
  mean stop the backdoor on MNIST and fail on CIFAR-10).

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
| E10 | `python -m dfl.exp E10 --variant headline_es` (early-stopping headline; also `sweep_0.5b`, `smoke`, `headline_1.5b`); flat grid: `python -m dfl.fedlora.run_flat --grid experiments/e10/flat_grid.yaml` (= `--variant flat`); deployed: `python -m dfl.exp E10 --variant deploy` (`deploy_smoke` on CPU) |
| E11 | `python -m dfl.exp E11` (emulation), `--variant deploy` |
| E12 | `python -m dfl.exp E12` |
| E13 | `python -m dfl.exp E13` (CIFAR-10 uplink), `--variant gossip`, `--variant mnist` |
| E14 | `python -m dfl.exp E14` (topologies), `--variant churn`, `--variant swim`, `--variant crash` |
| WS0 gate | `python -m dfl.deploy.local --config experiments/e5/base.yaml --replicas 3 --hosts 3 --scenario experiments/chaos/mixed.yaml name=chaos_mixed rounds=50` (twice), then `python -m dfl.checkers.post <first run> <second run>` |
| Integration-run systems view | `python analysis/systems.py` (newest `*_e5_integration_*` run, or `--run DIR`) |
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

## Appendix C: the proposal against what was delivered

The write-up of October 2026 (`DFL_Writeup.pdf`) set seven goals, fourteen experiments (E0–E13) and five
deliverables. Every goal and experiment was delivered. The table says where each one is.

| Goal | Delivered | Where |
|---|---|---|
| G1 specification-complete FedAvg | coordinator + 5 clients over gRPC on separate SLURM nodes; IID, Dirichlet 0.1 / 0.5 / 1.0, two-class splits; round ids, deadlines, minimum participation K; centralized baseline; per-client bytes; FedProx | Sections 3, 4 |
| G2 fault-tolerant control plane | own Raft (3 replicas), fencing, idempotent submissions, fixed-point deterministic aggregation; leader killed at every phase; Raft simulator 10,000 seeds | Section 5 |
| G3 SecAgg under dropouts and failover | Bonawitz et al. with X25519, ChaCha20, Shamir; survivor set committed before unmasking (C9), share-type persistence (C7); SecAgg+ | Section 6 |
| G4 Byzantine robustness | label flip, sign flip, backdoor, ALIE, adaptive; median, trimmed mean, Krum, Multi-Krum, norm clipping, FLTrust; robust aggregation over SecAgg groups of size g | Section 7 |
| G5 quantified privacy | DP-FedAvg, Opacus RDP accountant, central vs distributed noise sized for K; gradient inversion; loss-threshold and shadow-model MIA | Section 6 |
| G6 extensions | FedLoRA (naive, FFA, FLoRA, full; emulated and deployed); FedBuff (emulated and deployed); D-PSGD / AD-PSGD gossip with SWIM; compression with error feedback and CHOCO-gossip; exact and approximate unlearning | Sections 8, 9 |
| G7 verifiable claims | checkers C1–C10 post-run, live versions of C1, C2, C4–C7, C9, liveness monitors; every fault from a seeded chaos scenario | Sections 2, 5 |

**Deviations, and why.**

* *Hardware.* The proposal planned Docker containers on our laptops, connected by a wired switch, with no
  institute cluster. All deployed results ran instead on the institute's SLURM CPU cluster (1–5 nodes,
  one process per role), and the GPU work on a shared GPU server. These give a real network between
  nodes, more cores than our laptops, and room for the 1.5B model. Docker remains an optional extra
  (`deploy/docker/`): it needs root, which the cluster does not grant.
* *Fault injection.* `tc netem`, Toxiproxy and `docker kill` also need root or containers. We built a
  userspace equivalent: a TCP proxy on every node that applies per-link delay, jitter, bandwidth, loss
  and partitions, plus per-node agents that kill, pause and restart processes (Section 5).
* *Language model.* The proposal sized FedLoRA for GPT-2-class models up to 0.5B on laptop GPUs. With the
  GPU server we ran Qwen2.5-0.5B and 1.5B.
* *Numbering.* The proposal's E13 (gossip and compression) is split into E13 (compression) and E14
  (gossip and SWIM). E5 has eight injection points rather than seven (two are SecAgg-only).
* *Seeds.* Three seeds per configuration everywhere, except: the E10 0.5B sweep (one seed, a scouting
  sweep), the E10 flat-adapter grid (two seeds), E7 (deterministic cost measurements, one run per point;
  abort rates over 50 rounds per cell), E5 (five trials per point) and SWIM (five seeds).
* *Not built.* Raft snapshots, membership changes and pre-vote (the integration run measures what the
  missing pre-vote costs); re-keying a SecAgg round after a takeover during key exchange (such rounds
  abort); the active-adversary SecAgg additions (outside the honest-but-curious threat model).
* *C10 scope.* Cross-run reproducibility holds for runs with identical round membership, not across runs
  with timing faults (Section 5).

**Expected results against what we found.**

| The proposal expected | Found |
|---|---|
| FedAvg on IID reaches 95% of centralized; the gap widens as α falls | yes: 99.97% (MNIST) and 97.5% (CIFAR-10) of centralized; up to 13.5 points lost under two-class skew (E1) |
| sample weighting and FedProx partly close the gap | no: neither changes accuracy beyond the seed spread (E2) |
| bytes per round = 2·P·b·\|S\|; more local epochs buy fewer rounds | exactly; 4× fewer rounds on IID, much less under skew (E1, E3) |
| deadlines with minimum participation keep rounds committing under a 5× straggler | yes while K leaves slack (K ≤ 14 of 20); at K = 18 rounds abort and one seed stalls (E4) |
| failover in every phase: zero duplicates, identical result hashes | yes: 80 of 80 runs pass C1–C9; final model bit-identical in all plain runs; SecAgg kills during key exchange abort the round (E5) |
| masked sums equal plain sums; SecAgg cost linear, SecAgg+ logarithmic | yes: slopes 1.04 vs 0.20 in n; SecAgg+ pays with aborts above 10% dropout (E7) |
| robust aggregators cut backdoors at a clean-accuracy cost; the adaptive attacker beats some | yes, and on CIFAR-10 only Krum and Multi-Krum resist; ALIE hurts robust rules more than FedAvg (E8) |
| DP is useful only with hundreds of clients per round | yes: 100 per round keeps MNIST at 96.7% at ε = 5.7; with 20 per round the same noise leaves 53% (E9) |
| federated LoRA cuts bytes per round by orders of magnitude | 150× (FFA-LoRA vs full fine-tuning, 1.5B) and 450× (naive LoRA vs full, flat adapters) (E10) |

**Milestones and deliverables.** Raft passed 10,000 seeds, and the 200-round integration run under
mixed chaos had every checker green on 18 November, ahead of the 2 December milestone. Every experiment
runs from one command with fixed seeds (Appendix A). The ten checkers run after every deployed run. The
live demonstration has five acts plus an optional sixth, with recorded backups (Appendix B).
