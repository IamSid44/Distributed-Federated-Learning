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
for the RDP accountant, Hugging Face for the base language model and text corpora.

---

## 1. System model

| | Assumption | What we tolerate | Out of scope |
|---|---|---|---|
| Coordinator | 3 replicas, crash-stop with restart from disk | any minority crashed or partitioned | Byzantine coordinators |
| Clients | crash, straggle, rejoin; a minority may be Byzantine | dropouts down to K per round; 10–30% attackers | Sybil attacks |
| Network | asynchronous, messages delayed / lost / reordered; partitions | anything Raft tolerates | — |
| Server privacy | honest-but-curious server | learns only group sums (SecAgg) | side channels, collusion beyond threshold |
| Clipping | done on the client | honest clients | a malicious client skipping it (Section 8) |

Two execution modes run the **same plugin objects**: *emulation* (in-process, simulated clock,
hundreds of virtual clients) and *deployment* (separate OS processes over gRPC: 2 blob nodes,
3 Raft coordinator replicas, N clients). E0 shows they produce bit-identical models (Section 4).

## 2. Design

**Control plane / data plane.** Model and update tensors go to a content-addressed, replicated
blob store (SHA-256 keys, 1 MB chunks, two replicas). The coordinator's Raft log carries only
small commands with blob hashes: `OpenRound`, `UpdateAccepted`, `KeysCommitted`,
`SurvivorsCommitted`, `Aggregated`, `Committed`, `Aborted`. A round's state machine is applied
**only from committed log entries**, so every replica, and every future leader, agrees on exactly
which updates a round contains.

**Round state machine.** `OPEN → (KEYS → SHARES, SecAgg) → COLLECTING → (SURVIVORS → UNMASKING,
SecAgg) → AGGREGATED → COMMITTED`, with two abort paths (fewer than K inputs; a SecAgg group
below threshold). A round closes at its deadline (with one extension when fewer than K have
arrived) or early once every cohort member is in.

**Fencing and idempotency.** Every message carries a fence `(term, round_id)`. A client rejects
messages from an older term; the coordinator rejects submissions fenced by an older term
(`REJECTED_STALE_TERM`) or for a closed round (`REJECTED_LATE`). A client keeps every
submission of a round that has not committed and offers it again to a new leader, which answers
`DUPLICATE` if the earlier acceptance survived. Updates therefore count at most once (C2) and,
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
current-term commit rule (Figure 8), conflict-term backtracking, match index in the reply,
fsynced persistent state with torn-tail repair, and two liveness additions motivated by our
chaos runs (Section 5): **CheckQuorum** (a leader that has not heard from a majority within an
election timeout steps down) and the **Section 6 rule** (ignore RequestVote while a live leader
is known), so a node rejoining after a partition cannot depose a healthy leader.

**Invariant checkers.** Ten checkers run after every deployed run and live on the dashboard.
They trust only the longest log prefix a majority of replicas agree on.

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

All on MNIST with the CNN of McMahan et al. (1.66M parameters), N = 5 clients, K = 3, E = 2 local
epochs, B = 32, η = 0.05, 50 rounds, 3 seeds. The dataset and model are our choice.

**E1: FedAvg against a centralized baseline, IID and non-IID** (![](../figures/e1_accuracy.png)).
Centralized training reaches 99.30%. FedAvg matches it on IID data (99.27%) and loses little
under moderate label skew (Dirichlet α = 1.0 / 0.5: 99.24 / 99.22%); the cost appears only at
strong skew (α = 0.1: 98.96%, one seed 98.77%) and with two classes per client (98.14%). Bytes per
round are exactly 2 · P · 4 B · |S| = 66.5 MB, as predicted.

**E2: sample weighting and FedProx** (![](../figures/e2_weighting_fedprox.png)). Under quantity
skew, label skew (α = 0.1) and two-class splits, weighting by n_k vs uniform changes final
accuracy by under 0.1 points. FedProx with μ = 0.01 matches FedAvg; μ = 0.1 is worse everywhere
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

The same config and seed, once in-process and once as 9 processes over gRPC with 3 Raft
replicas, give **bit-identical final models for all 3 seeds** (identical SHA-256, maximum weight
difference 0.0; ![](../figures/e0_modes.png)). Because of this, the large sweeps (E6, E8, E9,
E13) run in emulation without hand-waving about transfer. E10 repeats the test on a language
model (Section 7).

## 5. Fault tolerance (E5 and the chaos engine)

**E5: kill the leader in every phase** (![](../figures/e5_failover.png)). For each failpoint
(before/after opening, during SecAgg key exchange, while collecting, after the deadline, during
unmasking, after aggregating, after committing) and each mode (plain, SecAgg), 5 trials:
**all 70 fault runs pass C1–C9**; a new leader is elected in 1.1–1.7 s (median) and the next
round commits 3–8 s after the crash. In 60 of 70 runs the final model is bit-identical to the
no-fault run with the same seed: the new leader resumes the round from the log and recomputes
the same aggregate (C3). The 10 exceptions are SecAgg kills during `after_open` and `keys`: key
material exchanged with the dead leader cannot be trusted, so the round aborts and reopens.
That is safe but shifts the round ids, which seed the training randomness.

**Raft torture harness.** An in-process simulator with deterministic seeds drops, duplicates,
delays and reorders messages, partitions the cluster, and crashes and restarts nodes, with a
fault profile drawn per seed (including a leader-killer profile and one-entry batches). It checks
election safety, log matching, leader completeness and state-machine safety after every event.
10,000 seeds pass. Five planted bugs are each caught within a few hundred seeds: voting twice in
a term, voting for a candidate with a stale log, committing an old-term entry by counting replicas
(the Figure 8 bug), a follower committing past the entries it verified, and truncating a log on
every AppendEntries. Half the seeds run with CheckQuorum off, because the leader churn it damps is
what exposes some of these bugs.

**Chaos engine (WS0).** Scenarios are YAML files keyed on round and phase, for example:

```yaml
- at: {round: 8, phase: after_aggregated}
  do: {kill: coordinator-leader}
- at: {round: 14, phase: collecting}
  do: {partition: leader}
- at: {round: 22}
  do: {netem: {client: 2, rate_kbps: 4000}}
```

Network faults are real: every directed link (client → replica, client → blob node, replica →
replica) goes through a fault proxy that delays, rate-limits or partitions the TCP stream, the
same faults `tc netem` and Toxiproxy inject (the Docker deployment uses `tc netem` directly).
Leader kills at a phase and Byzantine switches compile into the run config, so they fire at
exactly that point on every run. Nothing sleeps to fake a fault.

**The WS0 gate: 50 rounds under a mixed scenario** (3 leader kills in different phases, a leader
partition and heal, a 2 s ± 0.5 s client link, a 4 Mbit/s client link, a permanent client crash).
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
them: zero aborted rounds and identical models.

## 6. Privacy: secure aggregation and differential privacy

**SecAgg with consensus-backed unmasking.** Bonawitz et al. (2017): pairwise masks from X25519
key agreement and ChaCha20, self-masks, Shamir shares over GF(2^521 − 1), masks mod 2^32 over
updates quantized with a scale chosen so a group sum cannot wrap. The protocol's safety rests on
one rule: the server may learn, for each client, shares of its *secret key* (if it dropped) or of
its *self-mask seed* (if it survived), **never both**. Under failover that rule needs consensus:
the survivor set is committed to the Raft log **before any unmask request** (C9), and each client
persists which share type it revealed for each peer and refuses the other type to any later
leader (C7). Both hold in every E5 run, including the leader killed mid-unmasking.

**E7: what SecAgg costs** (![](../figures/e7_secagg_cost.png)). Client cost grows linearly with
group size (0.04 s at n = 5, 1.5 s at n = 80); server unmasking is 2 s at n = 80 with no dropouts
but 31 s at 30% dropout, because each dropped client's pairwise masks must be regenerated from its
reconstructed key. Upload overhead is at most 0.28%. Groups of g (rather than one group of the
whole cohort) bound both costs, at a robustness price (Section 8).

**E9: what an honest-but-curious server sees.** The Inverting Gradients attack (cosine loss + TV
prior) on one FedSGD update of the McMahan CNN (![](../figures/e9_inversion.png)):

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

**E9: what privacy costs in accuracy.** [pending: the grid finishes overnight. Client-level
DP-FedAvg with central vs distributed noise, 20 / 100 / 500 clients per round out of 1000, σ
from 0.3 to 2.0, ε at δ = 10⁻⁵ from the Opacus RDP accountant, plus loss-threshold and
shadow-model membership inference on every final model; figure
`figures/e9_accuracy_vs_epsilon.png`.] Distributed noise is sized for K = 0.7 × cohort survivors,
so with no dropouts the realized noise is √(cohort / K) ≈ 1.2× the central noise for the same ε:
that is the price of tolerating dropouts without weakening ε.

## 7. Robustness (E6, E8)

**E8: which defense survives which attack.** 20 clients, Dirichlet(0.5), 20 rounds; attacks:
label flip, sign flip (×4), backdoor (pixel trigger, boosted ×3), ALIE, and an adaptive backdoor
scaled to the benign median norm (![](../figures/e8_asr.png), ![](../figures/e8_accuracy.png)).
[Numbers below are seed 0; the 3-seed grid finishes overnight.]

* Undefended FedAvg diverges under sign flip at 10% attackers, and a backdoor reaches **100%
  attack success while clean accuracy stays at 98–99%**, the reason backdoors are dangerous.
* Coordinate median and trimmed mean hold at 10–20% attackers.
* Krum resists the backdoor but costs about 7.5 points of clean accuracy under non-IID data,
  because it keeps one client's update and that client's data is skewed.
* Norm clipping does not stop the backdoor: a backdoor does not need a large update.
* The adaptive attacker (who knows the defense) breaks Multi-Krum, and FLTrust fails at 30%.
* ALIE with the paper's z (≈ 0.13 here) sits almost on the benign mean and does nothing; runs
  with z = 1 and z = 2 show where it starts to bite [pending].

**E6: privacy vs robustness.** Robust aggregation cannot see individual updates under SecAgg; it
runs across group sums of size g (![](../figures/e6_group_size.png)). With 20% backdoor attackers,
median aggregation keeps the attack success at 1.5% at g = 1 (no privacy), 28% at g = 2, and
about 100% from g = 5: once most groups contain an attacker, every group mean is poisoned and
there is nothing left for the median to reject. Trimmed mean already fails at g = 2. **The group
size is a privacy dial that is also a robustness dial**, and they turn in opposite directions.

## 8. Federated LoRA on a language model (E10)

Qwen2.5-0.5B-Instruct, LoRA on the attention projections, 6 clients each holding one text
domain (math word problems, Python code, PubMed abstracts, Wikipedia, chat dialogue, news), so
the data is strongly non-IID.

* **Naive** LoRA averages A and B separately; the average of products is not the product of
  averages, so aggregation is inexact.
* **FFA-LoRA** freezes A at a seed-derived init shared by everyone and trains only B, so
  averaging is exact, and it sends half the bytes.
* **FLoRA** stacks the clients' adapters, which equals summing B_k A_k exactly, and merges the
  result into the base weights; the stacked rank grows with the number of clients.
* **Full fine-tuning** is the bytes reference: 2 GB per client per direction per round, against
  1.6 MB for an FFA-LoRA adapter at rank 8.

[pending: perplexity per domain, bytes and wall clock per round for every method and rank 4 / 8 /
16; figure `figures/e10_fedlora.png`.]

**The E10 gate.** 20 FFA-LoRA rounds ran through the 3-replica Raft control plane and the blob
store with 4 client processes sharing one 8 GB GPU (each client trains in a short-lived process
under a GPU lock, so an idle client holds no GPU memory). Every checker passes, mean held-out
perplexity over the 4 domains falls from 9.87 to 7.95, and **the deployed adapter is bit-identical
to the emulated one**: E0's guarantee holds for LLM fine-tuning too.

## 9. Beyond the plan: async, unlearning, compression, gossip

**E11: async FedBuff vs sync FedAvg** (![](../figures/e11_async_vs_sync.png)). 20 clients, 8 of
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
replays stored updates with calibrated directions at a sixth of the cost and forgets just as well
here, at a 0.07-point accuracy cost.

**E13: uplink compression (WS7)** (![](../figures/e13_compression.png)). The McMahan CNN, 10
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

**E14: gossip learning with SWIM membership (WS6)**: [pending: consensus distance vs spectral gap
and the effect of failure detection under node crashes; `figures/e14_gossip.png`.]

## 10. Limitations and threats to validity

* **Client-side clipping.** A malicious client can skip clipping and DP noise, and under SecAgg
  the server cannot check norms. Our defense is robust aggregation across group sums, which E6
  shows weakens as groups grow. Zero-knowledge norm proofs (RoFL) are the real fix; out of scope.
* **Honest-but-curious server only.** A malicious server could lie about survivor sets; the
  committed survivor set protects against a *failing* server, not a lying one.
* **Continuous-noise approximation.** Distributed DP adds Gaussian noise and then rounds to the
  fixed-point grid; the accountant analyses the continuous Gaussian. The Distributed Discrete
  Gaussian mechanism would make this exact.
* **Sampling assumption.** The RDP accountant assumes Poisson sampling of clients; we sample a
  fixed-size cohort without replacement, the usual approximation.
* **Inversion is a worst case.** E9's attack uses one SGD step at initialization with labels
  known. It shows what can leak, not what typically does.
* **One machine.** Deployment runs use separate processes on one laptop with faults injected per
  link; the three-machine Docker deployment (with `tc netem`) is provided but was not run on
  separate hardware. Timing results (E4, E11) are simulated or single-machine.
* **MNIST and a small CNN.** Robustness and privacy numbers (E6, E8, E9) would shift on harder
  data, where memorization and backdoors are easier.

## Appendix A: reproducing every figure

Each figure is produced by `analysis/<exp>.py` from the run directories under `runs/`, and each
summary CSV next to a figure lists the run id of every run behind it. Each run directory holds
the fully resolved config (and its hash), git SHA, seed, split manifest and hash, per-round
metrics, and the final model hash.

| Experiment | Command |
|---|---|
| E1 | `python -m dfl.exp E1 --seeds 0 1 2` |
| E2, E3, E4, E6, E8, E9, E13 | `python -m dfl.grid experiments/<exp>/grid.yaml` |
| E0, E5, E11 (deployed) | `python -m dfl.deploy.experiments e0` (`e5 --trials 5`, `e11`) |
| E7 | `python -m dfl.secagg.bench` |
| E9 inversion, shadow MIA | `python -m dfl.privacy.inversion`, `python -m dfl.privacy.shadow` |
| E10 | `python -m dfl.grid experiments/e10/grid.yaml`; deployed: `python -m dfl.deploy.local --config experiments/e10/deploy.yaml --replicas 3` |
| E12 | `python -m dfl.unlearning --seeds 0 1 2` |
| E14 | `python -m dfl.grid experiments/e14/grid.yaml` |
| WS0 gate | `python -m dfl.chaos.engine experiments/chaos/mixed.yaml` (twice), then `python -m dfl.checkers.post <both runs>` |
| Raft harness | `python -m dfl.raft.sim --seeds 10000 --workers 8` |

## Appendix B: the live demo

Five acts, each one chaos scenario starting from a pre-trained checkpoint and ending on the
checkers (`python -m dfl.demo prepare`, then `python -m dfl.demo act1` … `act5`, with
`python -m dfl.dashboard` on screen): (1) a throttled worker is rejected as late and a killed
worker is tolerated, rounds commit with K = 3; (2) the leader is killed mid-aggregation and the
new one recomputes the same aggregate; (3) inversion panels, then SecAgg with the leader killed
during unmasking, C7 and C9 green; (4) a backdoor under FedAvg vs grouped robust aggregation;
(5) FedLoRA rounds through the same control plane, adapter bytes vs full-model bytes, and a prompt
answered before and after.
