# 06. Experiments and results

One section per experiment: the question, the setup, how to run it, what to expect and why, and the result. Every experiment runs by ID through [experiments/registry.yaml](../experiments/registry.yaml):

```
python -m dfl.exp <ID> [--variant V] [--seeds 0 1 2] [--dry-run] [--backend slurm] [--no-plot]
```

Figures come only from [analysis/](../analysis/) scripts, which `dfl.exp` runs after the steps. How the runs are actually executed on the GPU server and the cluster is in chapter [05](05-codebase-and-operations.md), section 5.9.

**Which numbers are final.** The "Status of results" table of [report/REPORT.md](../report/REPORT.md) decides. Every result measured on the merged code (18 to 19 November, three seeds unless stated) is *final* there and quoted below. The MNIST specification runs (E1 to E4, E6) and the gradient inversion were rerun on 1 December on the final code, because their raw runs had not been archived; E1, E4 and E6 moved by at most 0.05 points, a few E2 and E3 final-round values by up to 1.7 points where a single seed dips at the last round (inside the seed spread; the last-five-round averages agree), and the inversion PSNRs by up to 5 dB. No conclusion changed. The raw runs of every result are now in `runs/_archive/`. The one *superseded* result is the 50-round E10 headline, which over-trained; its perplexity comparison is replaced by the early-stopping rerun (`headline_es`), and its byte numbers stand.

## 6.1 Overview

| ID | Question | Variants | Status (19 Nov 2026) |
|---|---|---|---|
| E0 | do emulation and deployment give the same model? | default | final (3 of 3 seeds bit-identical) |
| E1 | FedAvg vs centralized under skew | mnist, cifar, femnist | MNIST final, rerun 1 Dec (specification baseline; too easy); CIFAR-10 and FEMNIST final |
| E2 | sample weighting, FedProx | mnist, cifar | MNIST final, rerun 1 Dec (specification baseline); CIFAR-10 final |
| E3 | local epochs vs rounds and bytes | mnist, cifar | MNIST final, rerun 1 Dec (specification baseline); CIFAR-10 final |
| E4 | stragglers, deadlines, `K`, crashes | mnist, cifar | MNIST final, rerun 1 Dec (specification baseline); CIFAR-10 final |
| E5 | leader failover and chaos | failpoints, chaos, integration | failpoint matrix final (80 runs); chaos scenarios and 200-round integration run final (all checkers green) |
| WS0 | 50 rounds of mixed chaos, twice, same result | (cluster script) | final: C10 fails under partitions |
| RAFT | Raft safety over many seeds | default | final (10,000 seeds with 3 replicas, 2,000 with 5; `figures/raft_sim_summary.log`) |
| E6 | group size vs backdoor | mnist, cifar | MNIST final, rerun 1 Dec, but degenerate by construction; CIFAR-10 final |
| E7 | SecAgg cost | default, large | final (classic vs SecAgg+ vs plain to n = 1000, abort rate) |
| E8 | defense × attack × fraction | mnist, cifar | final (3 seeds, 378 runs each) |
| E9 | DP cost, MIA, gradient inversion | mnist, cifar, inversion, shadow | final |
| E10 | federated LoRA | smoke, sweep_0.5b, headline_1.5b, headline_es, flat, deploy, deploy_smoke | (a) 1.5B headline with early stopping final (`headline_es`; the 50-round `headline_1.5b` is superseded); (b) flat grid final; deployed gate final (adapter bit-identical to emulation) |
| E11 | async FedBuff vs sync | default, deploy | final (emulated and deployed) |
| E12 | unlearning | default | final (exact = retrain in 21 of 21 runs) |
| E13 | update compression | cifar, gossip, mnist | final |
| E14 | gossip learning and SWIM | topo, churn, swim, crash | final |

---

## E0. Emulation versus deployment

**Question.** Both modes share the plugins. Do they reach the *same* model from the same seed?

**Setup.** [experiments/e0/base.yaml](../experiments/e0/base.yaml): the 5-client MNIST spec model, IID, 20 rounds, a generous fixed deadline so nobody is late. Emulation in one process; deployment with 3 Raft replicas, 2 blob nodes and 5 client processes over gRPC. Seeds 0, 1, 2. `device: cpu` on both sides and the same intra-op thread count (the E0 driver sets `OMP_NUM_THREADS` for both, [cpus.py](../dfl/common/cpus.py)).

**Run.** `python -m dfl.exp E0` (= `python -m dfl.deploy.experiments e0 --seeds 0 1 2`).

**Expect.** Bit-identical final models (same SHA-256, maximum weight difference 0.0), stronger than the writeup's "within quantization error". Why: fixed-point aggregation in client-id order, and all randomness keyed by `(seed, client, round)`. The pre-fix run was bit-identical for all 3 seeds; this rerun is the regression check for the later fixes. Scope: plain FedAvg, IID, no faults.

**Result (final).** Rerun on the merged code (SLURM CPU nodes, 18 Nov): still bit-identical for all 3 seeds (identical SHA-256, maximum weight difference 0.0), final accuracy 99.34 / 99.29 / 99.26%. This is what lets the large sweeps (E6, E8, E9, E13) run in emulation. A rerun on other hardware must keep the device and the intra-op thread counts matched.

## E1. FedAvg versus centralized under label skew

**Question.** How much accuracy does FedAvg lose as data gets more non-IID?

**Setup.** MNIST: [spec_base.yaml](../experiments/spec_base.yaml), `mnist_cnn`, `N = 5` all selected, `K = 3`, `E = 2`, batch 32, lr 0.05, 50 rounds, splits IID, Dirichlet 1.0 / 0.5 / 0.1, two-class, plus a centralized baseline with matched epochs; 3 seeds. CIFAR-10: [e1/cifar_grid.yaml](../experiments/e1/cifar_grid.yaml), `N = 100` (500 samples each), cohort 20, `K = 14`, `E = 2`, 300 rounds, GroupNorm CNN, same five splits. FEMNIST: [e1/femnist_grid.yaml](../experiments/e1/femnist_grid.yaml), 200 clients each one real writer (`natural`) vs an IID reshuffle, cohort 20, 200 rounds.

**Run.** `python -m dfl.exp E1` (MNIST), `--variant cifar`, `--variant femnist`.

**Expect.** The gap to centralized widens as α falls and is largest for two-class. On MNIST the gap is tiny (too easy); on CIFAR, where the model plateaus near 70%, it should be clearly visible. FEMNIST's natural split shows whether real non-IID data hurts like synthetic skew.

**Result (MNIST, final).** Mean of 3 seeds:

| Split | Accuracy |
|---|---|
| centralized | 99.31% |
| IID | 99.26% |
| Dirichlet 1.0 / 0.5 / 0.1 | 99.25% / 99.20% / 98.93% |
| two-class | 98.17% |

Bytes per round are exactly `2 · P · 4 · 5 = 66.5 MB`. Every split meets "95% of centralized" trivially.

**Result (CIFAR-10 and FEMNIST, final).** CIFAR-10: centralized 78.6%; FedAvg IID 76.6%, Dirichlet 1.0 / 0.5 / 0.1: 74.9 / 73.9 / 68.9%, two-class 65.1%. Skew now costs up to 13.5 points, and only IID stays within 95% of centralized. FEMNIST: IID 85.9%, natural writer split 82.0%, centralized 85.3%; real feature skew costs 4 points.

## E2. Sample weighting and FedProx

**Question.** Does weighting by `n_k` help under quantity skew, and does FedProx help under label skew?

**Setup.** MNIST: [e2/grid.yaml](../experiments/e2/grid.yaml), `N = 5`, 30 rounds, splits quantity, Dirichlet 0.1, two-class; weighted, unweighted, FedProx `μ = 0.01` and `0.1`; 3 seeds. CIFAR: [e2/cifar_grid.yaml](../experiments/e2/cifar_grid.yaml), `N = 100`, cohort 20, 200 rounds, quantity and Dirichlet 0.1, weighting × FedProx (36 runs).

**Run.** `python -m dfl.exp E2`, `--variant cifar`.

**Expect.** Weighting matters only when client sizes differ a lot *and* their data differ; FedProx helps when drift is strong, and a too-large `μ` holds clients too close to a poor global model.

**Result (MNIST, final).** Weighted vs unweighted differ by under 0.1 points everywhere (inside the seed spread). FedProx `μ = 0.01` stays within 0.3 points of FedAvg over the last five rounds (one seed dips at the final round); `μ = 0.1` is worse (−0.7 points under two-class, −0.3 under Dirichlet 0.1). So on MNIST with 5 clients, the writeup's "weighting and FedProx partly close the gap" is **not supported**.

**Result (CIFAR-10, final).** Still no difference beyond the seed spread: 66.6 to 67.3% under Dirichlet 0.1, 75.6 to 76.4% under quantity skew; unweighted FedProx with `μ = 0.1` is lowest in both (−0.6 points). The writeup's claim is not supported on CIFAR-10 either.

## E3. Local epochs versus rounds

**Question.** How does local computation trade against communication?

**Setup.** MNIST: [e3/grid.yaml](../experiments/e3/grid.yaml), `N = 5`, 15 rounds, IID and two-class, `E ∈ {1, 2, 5, 10}`, rounds and bytes until a target accuracy; 3 seeds. CIFAR: [e3/cifar_grid.yaml](../experiments/e3/cifar_grid.yaml), `N = 100`, cohort 20, IID and Dirichlet 0.5, 200 rounds, targets 50 / 60 / 65 / 70% and 95% of centralized.

**Run.** `python -m dfl.exp E3`, `--variant cifar`.

**Expect.** More local epochs cut rounds on IID data but help little under strong skew, because extra epochs are spent drifting (chapter [01](01-foundations.md), B.4).

**Result (MNIST, final).** IID: reaching 99% takes 6.3 rounds (421 MB) at `E = 1` and 2 rounds (133 MB) at `E = 10`, saturating at `E = 5`. Two-class: 95% of centralized takes 7.3 rounds at `E = 1` and 6.3 at `E = 10`; 97% takes about 14 rounds whatever `E` is; 98% is never reached in 15 rounds. The writeup's "10 to 100× fewer rounds" is not reproduced in this easy regime.

**Result (CIFAR-10, final).** More local epochs still buy communication. IID: 70% takes 127 rounds (3.8 GB) at `E = 1` and 32 rounds (0.96 GB) at `E = 10`, about 4× fewer. Under Dirichlet 0.5 the saving shrinks (168 → 52 rounds) and costs 3× the computation (516 vs 168 epochs of local work). Final accuracy peaks at `E = 2` (75.9% IID, 73.7% Dirichlet 0.5) and falls slightly for larger `E`: client drift.

## E4. Stragglers, deadlines, minimum participation and crashes

**Question.** Do deadlines and `K` keep rounds committing under slow or crashed clients, and what does it cost?

**Setup.** Simulated clock: client time = `samples·E / 4000 per s × slowdown + transfer`. MNIST: [e4/grid.yaml](../experiments/e4/grid.yaml), `N = 5`, fixed `T = 15 s`, 30 rounds, `K ∈ {2, 3, 4}`, one client slowed 1×/3×/5×, one crashing from round 10 or not. CIFAR: [e4/cifar_grid.yaml](../experiments/e4/cifar_grid.yaml), `N = 50`, cohort 20, `K ∈ {10, 14, 18}`, 20% stragglers, 10% crashes, Dirichlet 0.5.

**Run.** `python -m dfl.exp E4`, `--variant cifar`.

**Expect.** Stragglers cost wall-clock time (each round waits out the deadline) but not accuracy while enough clients remain; when fewer than `K` can ever arrive the run stalls: safe, not live (chapter [01](01-foundations.md), B.6).

**Result (MNIST, final).**

| Case | Committed / aborted | Simulated time |
|---|---|---|
| no straggler | 30 / 0 | 215 s |
| `K = 2` or `3` with a 3× or 5× straggler, or `K = 4` with a 3× straggler; no crash | 30 / 0 (30 late rejections) | 450 s |
| `K = 4`, 3× straggler + crash | 30 / 0 (extensions rescue rounds) | 537 s |
| `K = 4`, 5× straggler + crash | 10 / 110: stalled | 2625 s |

Accuracy stays at 99.2 to 99.3% where rounds commit.

**Result (CIFAR-10, final).** With `K = 10` or `14` of a cohort of 20, 3× and 5× stragglers and 10% crashes cost at most 1 point and every round commits. At `K = 18` the margin is gone: with 5× stragglers 230 rounds abort, the simulated run takes 555 s instead of 116 s, only 86 to 93 of 100 rounds commit, and one seed in three stalls. As on MNIST, safety is never violated. The fix for the stall is over-selection (E11).

## E5. Leader failover: failpoints, chaos scenarios, 200-round integration run

**Question.** Does killing, partitioning or slowing the coordinator ever lose a committed round or count an update twice?

**Setup.** [e5/base.yaml](../experiments/e5/base.yaml): 3 Raft replicas, 2 blob nodes, 5 clients, `small_cnn`, 4 rounds. Three variants:

- `failpoints`: the leader is killed at each of the 8 failpoints (6 in plain mode, 8 with SecAgg) in round 1, 5 trials each, plus a no-fault reference per seed: 80 runs, one node.
- `chaos`: four scenarios ([leader_kill](../experiments/chaos/leader_kill.yaml), [partition_leader](../experiments/chaos/partition_leader.yaml), [slow_links](../experiments/chaos/slow_links.yaml), [client_churn](../experiments/chaos/client_churn.yaml)), 10 rounds, 8 clients, on 3 cluster nodes.
- `integration`: 200 rounds of CIFAR-10 with SecAgg+ under [mixed_200](../experiments/chaos/mixed_200.yaml) (delays everywhere, bandwidth squeezes, repeated leader partitions and kills, follower pauses, client churn, a final heal), submitted on 5 nodes after the chaos jobs succeed.

**Run.** `python -m dfl.exp E5` (failpoints), `--variant chaos`, `--variant integration --backend slurm` (or the cluster scripts, chapter 05).

**Expect.** Every post-run checker green. New leader in about 1.1 to 1.7 s (this measures the 1 to 2 s election timeout, not Raft), next commit a few seconds later. Final model identical to the no-fault run with the same seed, **except** SecAgg kills at `after_open` and `keys`, which abort and reopen the round by design (key-exchange state was in the dead leader's memory), shifting the round ids that seed training. The pre-fix sweep matched this: all 70 fault runs passed C1 to C9, 60 of 70 bit-identical, the 10 exceptions exactly those two SecAgg cells.

**Result, failpoint matrix (final; 3 replicas on SLURM CPU nodes, 18 Nov).** **All 80 runs pass C1 to C9.** A new leader is elected in 1.1 to 1.7 s (median per point) and the next round commits 1.7 to 6.2 s after the crash: about 2 s when the crash lands mid-round (collecting, after the deadline, unmasking, after aggregating), about 6 s when it lands between rounds and the new leader first waits for the clients to re-join. In 30 of 30 plain and 30 of 40 SecAgg fault runs the final model is bit-identical to the no-fault run with the same seed; plain mode never loses a round. The 10 exceptions are exactly the SecAgg kills during `after_open` and `keys`: the round aborts and reopens (re-keying on takeover was not built), which is safe but shifts the round ids that seed training.

**Result, chaos scenarios (final).** All four scenarios pass every checker.

**Result, 200-round integration run (final).** CIFAR-10, SecAgg+ on every round, 3 replicas, 2 blob nodes and clients on 5 nodes, under the mixed scenario: **all checkers green**. 24 leader terms with one leader each (C1), 3,995 accepted updates each counted once (C2), all 200 committed aggregates recomputed bit for bit (C3), 43,862 SecAgg+ share reveals checked (C7), 200 unmask requests checked (C9).

**Inside the integration run** (`python analysis/systems.py`, which reads only the run's event, chaos and metrics logs and the replicas' Raft logs; `sys_integration.png`, `sys_summary.csv`, `sys_faults.csv`). 200 rounds took 20 minutes, with 11 leader faults, 10 follower pauses, 27 client kills and four 2-minute uplink squeezes.

- **The control plane stays small.** Each replica's Raft log holds 627 kB for all 200 rounds, 3.1 kB per round, while a round moves 30 MB of model and update tensors through the blob store. Client–coordinator control traffic is 68 kB per round, 0.23% of the data. Keeping tensors out of the log is what lets every replica keep its whole log without snapshots.
- **Where a round's time goes.** A clean round takes 2.9 s (median; p95 4.1 s): SecAgg+ key exchange 1.3 s, local training and upload 1.1 s, survivor commit + unmasking + aggregation 0.47 s, the Raft commit of the result 0.05 s. On this small model the privacy protocol's coordination, not training, is the largest phase. The uplink squeeze (100 Mbit/s, 40 ms delay) raises the round to 3.8 s.
- **What a leader fault costs.** A new leader is elected 1.1 to 1.6 s after a leader kill or partition (median 1.3 s). The one exception, 7.4 s, is a leader killed while a follower was paused: no majority existed until the pause ended, and Raft correctly waited. A leader kill on its own costs 2.6 to 3 s to the next commit (3 of the 6 kills); the other 3 coincided with a follower pause or a partition and cost 8 to 22 s. A partitioned leader costs 8 to 17 s: its clients notice only after two missed heartbeats (`leader_misses`), and the new leader waits up to 12 s for the previous round's contributors before it reopens. The 3 aborted rounds are the 3 leader changes that landed during SecAgg+ key exchange (no re-keying, as in E5).
- **The cost of no pre-vote, measured.** 7 of the 23 leader changes followed no leader fault: in 7 of the 10 follower pauses, the frozen follower's election timer fired on resume, it started an election with a higher term, and that term deposed a healthy leader. Each cost 1.1 to 1.8 s without a leader and never safety. Pre-vote would have removed all 7. The term reached 56 for 24 leaders, because split votes after a fault take extra terms.
- **Client crashes are nearly free.** Of the 13 rounds that took longer than 8 s, 5 had a leader fault and 8 had a client die *during* SecAgg+ key exchange or unmasking, where the leader waits out a timeout for that client's message. A crash anywhere else adds 0.5 s to the median round.

## WS0 gate. Two runs under mixed chaos agree

**Question.** Is the whole system reproducible under faults: do two runs of the same chaotic scenario give the same result?

**Setup.** [mixed.yaml](../experiments/chaos/mixed.yaml), 50 rounds, 3 nodes: leader kills in different phases (one an `after_aggregated` failpoint), a leader partition and heal, slow client links, a bandwidth-limited link, a permanent client crash. Run twice, then `python -m dfl.checkers.post RUN_1 RUN_2` (C10 across runs).

**Run.** [cluster_batch2.sh](../scripts/server/cluster_batch2.sh), or locally `python -m dfl.deploy.local --config experiments/e5/base.yaml --replicas 3 --hosts 3 --scenario experiments/chaos/mixed.yaml name=chaos_mixed rounds=50` twice.

**Expect.** Every checker green and the two runs agree round by round and on the final hash, even though different leaders die and win. The pre-merge version of this gate (on the `deploy-mode` branch's fault proxy) found three liveness bugs that unit tests missed, all now fixed (chapter [02](02-raft-and-rounds.md), section 2.8).

**Result (final): C1 to C9 green in every run, but C10 fails in all four pairs**, each for a different reason (on the `deploy-mode` branch, with its fault proxy, two runs had agreed).

| Pair | Scenario | Runs diverge at | Cause |
|---|---|---|---|
| 1 | `mixed` | round 14 (partition) | a real bug: clients kept streaming to the partitioned leader and never re-joined the new one (fixed: after two missed or rejected heartbeats, `leader_misses`, a client cancels the stream and re-joins the current leader) |
| 2 | `mixed`, 20 s deadline | round 4 | an update arrived just before the deadline in one run and just after it in the other |
| 3 | `mixed` | round 4 | the 2 s ± 0.5 s link put one client on the deadline boundary |
| 4 | `mixed_failover` (no link faults, 60 s deadline) | round 15 | after the heal, a client re-joined the new leader in time for round 15 in one run only |

Pairs 2 to 4 are not bugs: C10 holds only while both runs see the same membership in every round, and a deadline or re-join landing on different sides of a round boundary changes who contributes. Each run on its own is correct. Making C10 hold here would need a new leader to wait for every previous contributor, trading liveness for reproducibility; the project kept the current behaviour and states the scope: **C10 holds for runs with identical round membership (E0, E5 plain mode), not across runs with timing faults.**

## RAFT. Randomized Raft simulation

**Question.** Does the Raft core keep its safety properties under drops, duplicates, reordering, partitions and crashes?

**Setup.** [raft/sim.py](../dfl/raft/sim.py) (chapter [02](02-raft-and-rounds.md), section 2.11): 10,000 seeds with 3 replicas and 2,000 with 5, a fault profile per seed, half with CheckQuorum off, log matching checked after every step.

**Run.** `python -m dfl.exp RAFT` (ran on the GPU server's CPUs with 24 workers).

**Expect.** Zero violations; the planted-bug tests show the harness would catch real bugs.

**Result (final).** All 10,000 seeds (3 replicas) and all 2,000 seeds (5 replicas) pass on the merged code with every fix (18 Nov 2026). Five planted bugs are each caught within a few hundred seeds: voting twice in a term, voting for a candidate with a stale log, committing an old-term entry by counting replicas (the Figure 8 bug), a follower committing past the entries it verified, and truncating a log on every AppendEntries. The simulator's election timeouts (150 to 300 ms) are shorter than the deployment's (1 to 2 s).

## E6. Group size versus backdoor success

**Question.** How does the SecAgg group size `g` trade privacy for robustness?

**Setup.** MNIST: [e6/grid.yaml](../experiments/e6/grid.yaml), `N = 20`, 20% backdoor attackers (boost 3), Dirichlet 0.5, `small_cnn`, 20 rounds, median and trimmed mean (`β = 0.25`) across group means, `g ∈ {1, 2, 5, 10}`, 3 seeds. CIFAR: [e6/cifar_grid.yaml](../experiments/e6/cifar_grid.yaml), `N = 100`, cohort 50 (so 10 groups even at `g = 5`), `g ∈ {1, 2, 5, 10, 25}`, `f ∈ {0.1, 0.2}`, FedAvg / median / trimmed / Krum, 120 runs; each round logs `groups` and `poisoned_groups`.

**Run.** `python -m dfl.exp E6`, `--variant cifar`.

**Expect.** ASR rises with `g` along `1 − (1 − f)^g` (chapter [03](03-privacy-and-robustness.md), B.4); with too few groups the robust rules collapse to the mean.

**Result (MNIST, final, degenerate by construction).** Median keeps ASR at 1.5% at `g = 1`, 28% at `g = 2`, about 100% from `g = 5`; trimmed mean is 2.6% at `g = 1` and already fails at `g = 2`. Clean accuracy stays 98.5 to 98.7%. At `g ≥ 5` there are only 4 or 2 group means, so median and trimmed mean compute the same thing (identical rows).

**Result (CIFAR-10, final).** The measured poisoned-group fraction matches `1 − (1 − f)^g` to within 2 points everywhere (e.g. 0.68 vs 0.67 at `f = 0.2`, `g = 5`). Median and trimmed mean do not stop this backdoor even without grouping (ASR 72% and 87% at `g = 1`, `f = 0.1`), so grouping can only make them worse (94% and 96% at `g = 5`). Krum is the one rule that resists at `g = 1` to `2` (ASR 3 to 10%), and it loses exactly as predicted once most groups are poisoned: at `f = 0.2`, ASR 8% at `g = 2` (36% of groups poisoned), 84% at `g = 5` (67%), 96% at `g = 10`. Its clean-accuracy cost shrinks with `g` (31 to 34% at `g = 1`, 58 to 59% at `g = 5`, against 66% for FedAvg), because it then picks a group mean rather than one skewed client. With a non-degenerate design the MNIST conclusion holds: **every step of privacy (larger `g`) is paid in robustness**.

## E7. What secure aggregation costs

**Question.** How does SecAgg's cost grow with group size and dropouts, and does SecAgg+ make it logarithmic?

**Setup.** [secagg/bench.py](../dfl/secagg/bench.py): the real protocol in one process, no network, asserting masked sum = plain sum. `default`: `d = 1,663,370` (the MNIST model), `n ∈ {5, 10, 20, 40}`, dropout 0 to 0.3, classic vs SecAgg+ vs plain, 2 repetitions. `large`: `d = 100,000`, `n` from 10 to 1000 (classic stops at 200), one array task per `n`.

**Run.** `python -m dfl.exp E7`, `--variant large`.

**Expect.** Classic per-client cost linear in `n` (log-log slope about 1), SecAgg+ close to logarithmic (a small local check gave a slope of about 0.28); server cost grows with dropped × surviving clients, because each dropout's masks must be regenerated against every survivor.

**Result (`large`, final).** `d = 100,000`, `n = 10` to `1000` (classic stops at `n = 200`, where its server cost already reaches seconds). The log-log slopes against `n` are the result:

- **Per-client CPU**: classic slope 1.04 (5 ms at `n = 10`, 107 ms at `n = 200`); SecAgg+ slope 0.20 (4 ms at `n = 10`, 10 ms at `n = 1000`), i.e. logarithmic.
- **Per-client protocol traffic** (keys, shares; the masked vector itself is the same 400 kB for all three): classic slope 1.02 (4.6 kB → 97 kB at `n = 200`); SecAgg+ slope 0.19 (4.1 kB → 9.9 kB at `n = 1000`), about 2.5% on top of the masked vector at `n = 1000`.
- **Server** (sum + unmask, no dropouts): classic 3.2 s at `n = 200`; SecAgg+ 0.055 s at `n = 200` and 0.30 s at `n = 1000`; plain 0.03 s at `n = 1000`. Dropouts cost the server the most: at `n = 200` and 20% dropout, classic takes 4.9 s and SecAgg+ 0.18 s.

SecAgg+ pays for this in liveness: a dropped client's masks can be removed only if at least `t` of its `k` neighbours survive, and every neighbourhood must pass. Abort rate per round (50 rounds of random dropouts per cell, `d = 10,000`):

| dropout | n = 50 (k = 12) | 100 (14) | 200 (16) | 500 (18) | 1000 (20) |
|---|---|---|---|---|---|
| 10% | 0% | 0% | 0% | 0% | 0% |
| 20% | 0% | 8% | 10% | 20% | 20% |
| 30% | 50% | 64% | 82% | 98% | 100% |

With 30% dropout the *average* neighbourhood keeps `0.7k > t` survivors, but with `n` neighbourhoods per round the worst one falls below `t` almost surely as `n` grows. Classic SecAgg (one threshold over the whole group) did not abort in any run (`n ≤ 200` at up to 20% dropout, `n ≤ 40` at 30%). So SecAgg+ is the right choice up to about 10% dropout; beyond that, `k` or `t` must change, trading cost or security for liveness.

## E8. Which defense survives which attack

**Question.** Defense × attack × attacker fraction: accuracy and backdoor success.

**Setup.** MNIST: [e8/grid.yaml](../experiments/e8/grid.yaml), `N = 20`, all participate, `K = 10`, `small_cnn`, 20 rounds, Dirichlet 0.5; 7 defenses (FedAvg, median, trimmed, Krum, Multi-Krum, NormClip, FLTrust) × 5 attacks × 10/20/30% plus clean baselines and ALIE with `z = 1, 2`; 3 seeds (378 runs). CIFAR: [e8/cifar_grid.yaml](../experiments/e8/cifar_grid.yaml), `N = 100`, cohort 30, 100 rounds, 378 runs (the same defenses, attacks and fractions, clean baselines and ALIE `z = 1`). FLTrust's 100-sample root set is carved out of the held-out test data and removed from evaluation.

**Run.** `python -m dfl.exp E8`, `--variant cifar`.

**Expect.** Median and trimmed mean hold at 10 to 20% and weaken at 30%; Krum resists backdoors but costs clean accuracy under non-IID data (it keeps one skewed client's update); NormClip does not stop backdoors; the adaptive attacker breaks Multi-Krum; FLTrust weakens at 30%; undefended FedAvg diverges under sign flip. (The single-seed pre-change MNIST run showed all of these, with Krum about 7.5 points below FedAvg on clean data.)

**Result (final, 3 seeds).** Backdoor attack success (ASR), MNIST / CIFAR-10:

| attackers | FedAvg | median | trimmed | Krum | Multi-Krum | norm clip | FLTrust |
|---|---|---|---|---|---|---|---|
| backdoor 10% | 99 / 95% | 0.4 / 70% | 0.4 / 75% | 1.1 / 0.5% | 0.3 / 3% | 42 / 89% | 1.3 / 87% |
| backdoor 20% | 100 / 98% | 1.4 / 94% | 2.0 / 95% | 0.9 / 6% | 0.3 / 4% | 99 / 96% | 36 / 95% |
| backdoor 30% | 100 / 98% | 16 / 97% | 43 / 97% | 1.3 / 6% | 0.3 / 3% | 100 / 98% | 83 / 97% |
| adaptive 10% | 37 / 88% | 0.4 / 68% | 0.4 / 72% | 0.9 / 3% | 43 / 73% | 40 / 89% | 1.4 / 86% |
| adaptive 20% | 98 / 95% | 1.5 / 93% | 1.7 / 94% | 1.1 / 18% | 100 / 93% | 99 / 96% | 36 / 95% |

- Undefended FedAvg collapses under sign flip (MNIST 64.5% at 10% attackers, chance level from 20%; CIFAR-10 53% / 17% / 10%), and a backdoor reaches **99 to 100% attack success while clean accuracy stays at 98.7%**.
- **Label flipping is the weakest attack.** On MNIST it hurts undefended FedAvg only at 30% attackers (67.7%, one seed 24.7%), and every robust rule keeps 98%. On CIFAR-10 it costs FedAvg 1 to 7 points (63.5 / 62.1 / 57.4% at 10 / 20 / 30%), and no robust rule does better, because each starts lower on this non-IID data (no attacker: median 61.2%, Multi-Krum 56.8%, FLTrust 59.2%).
- **On MNIST** median and trimmed mean stop the backdoor at 10 to 20% and leak at 30% (16% and 43% ASR). Multi-Krum stops the plain backdoor but the adaptive attacker breaks it. Norm clipping does not stop the backdoor, and FLTrust leaks from 20% (36%; 83% at 30%).
- **On CIFAR-10 only Krum and Multi-Krum stop the backdoor**; median, trimmed mean, norm clipping and FLTrust all let it through (68 to 98%). Benign updates on the harder, skewed task disagree so much that the poisoned coordinates sit inside the benign spread. Robustness results do not transfer from MNIST.
- Krum's protection is paid in clean accuracy: 91.0 vs 98.7% on MNIST and 32.8 vs 64.7% on CIFAR-10 with no attacker (Multi-Krum: 97.8% and 56.8%). Each round logs `krum_guarantee`.
- ALIE with the paper's `z` (about 0.13 here) does nothing on MNIST, and neither do `z = 1` or `2`. On CIFAR-10 it bites and hurts the robust rules more than FedAvg: at 30% attackers FedAvg keeps 59.2% but median 41.9%, trimmed mean 45.4%, Krum and Multi-Krum 32%; at 20% with `z = 1`, Multi-Krum falls to 38.8%.

## E9. Differential privacy, membership inference, gradient inversion

**Question.** What does privacy cost in accuracy, does distributed noise match central noise, and what does an attacker get?

**Setup.** MNIST: [e9/grid.yaml](../experiments/e9/grid.yaml), 1000 clients of 60 samples, `small_cnn`, lr 0.2, 100 rounds, `C = 0.4` (median update norm of the first unclipped rounds). CIFAR: [e9/cifar_grid.yaml](../experiments/e9/cifar_grid.yaml), 1000 clients of 50 samples, lr 0.1, 150 rounds, `C = 0.4` from the clipping pilot ([pilot/cifar_dp_clip.yaml](../experiments/pilot/cifar_dp_clip.yaml): median update norm 0.41). Both: cohorts 20 / 100 / 500, `K = 0.7 × cohort`, central vs distributed, `σ ∈ {0.3, 0.5, 0.8, 1.2, 2.0}`, plus no-DP and clip-only references (108 runs each), ε at `δ = 10⁻⁵` from Opacus, loss-threshold MIA on every final model, then the shadow-model MIA over the finished grid. Gradient inversion separately.

**Run.** `python -m dfl.exp E9` (MNIST grid, inversion, shadow), `--variant cifar`, `--variant inversion`, `--variant shadow`.

**Expect.** Accuracy falls as `σ` rises and recovers with bigger cohorts (noise on the average shrinks as `1/m`); distributed is somewhat worse than central at the same ε because of the built-in 1.43× variance; MIA AUC near 0.5 under DP and above it without.

**Result, gradient inversion (final).**

| What the server sees | PSNR | SSIM |
|---|---|---|
| one client's update, 1 image | 33.7 dB | 0.93 |
| one client's update, batch of 4 | 36.2 dB | 0.93 |
| clipped + noise, scale 10⁻³ | 29.7 dB | 0.89 |
| clipped + noise, scale 10⁻² | 16.7 dB | 0.61 |
| one client's distributed-DP share (σ = 1, K = 14) | 10.2 dB | 0.01 |
| SecAgg sum of 20 single-image updates | 29.3 dB | 0.86 |

Plain updates give the digit back almost exactly; a distributed-DP share destroys it. Caveat worth stating: at one step from initialization with labels known, even the SecAgg *sum* of 20 updates still inverts to recognizable digits. SecAgg hides who contributed what, not what the batch contained; the worst-case protection is DP.

**Result, accuracy vs ε (final, MNIST and CIFAR-10, 3 seeds per point).** Remember that distributed noise sized for `K = 0.7 × cohort` is `√(cohort / K) ≈ 1.2×` the central noise (1.43× the variance) when nobody drops.

- **Cohort size decides what DP costs.** Noise is added once per round to a sum over the cohort, so a larger cohort dilutes it. With 100 clients per round, MNIST keeps 96.7% at ε = 5.7 (σ = 1.2) and 95.7% at ε = 2.6 (no DP: 97.7%); with 20 per round the same σ drops it to 53% (ε = 1.2), and σ = 2 (ε = 0.46) does not train at all. With 500 per round accuracy is unaffected (97.2% at σ = 2), but sampling half the population each round makes ε large (15 at σ = 2).
- **CIFAR-10 pays more.** With 100 per round: 56.7% without DP, 47.6% at ε = 6.9, 42.3% at ε = 3.2; with 20 per round, 30% at ε = 3.6.
- **Distributed noise costs a little more than central**, as the 1.2× predicts: at 100 per round and σ = 2, 94.9 vs 95.7% (MNIST) and 39.1 vs 42.3% (CIFAR-10).

**Result, membership inference (final): a negative result.** The *Expect* above (AUC above 0.5 without DP) did not hold. The loss-threshold attack gives AUC 0.44 to 0.49 on MNIST and 0.47 to 0.52 on CIFAR-10 (per sample and per client); the shadow-model attack (4 shadow models per dataset, `figures/*e9_shadow.csv`) gives 0.47 to 0.48 and 0.49 to 0.51, for every cohort, mode and σ, **with and without DP**. Each sample is a tiny fraction of an aggregate over many clients and the models are not overfit, so sample-level membership leaks at chance level and DP's protection cannot be shown this way here. (MNIST sits slightly below 0.5 because the non-members come from the test set, which is slightly easier.) The measurable protection is against gradient inversion (above) and against a client's canaries (E12, MIA AUC 0.79 before unlearning).

## E10. Federated LoRA

**Question.** How much does naive A/B averaging lose against exact FFA-LoRA and FLoRA and full fine-tuning, how many bytes does LoRA save, and does deployment reproduce emulation for an LLM?

**Setup** (chapter [04](04-extensions.md), 4.2).

- `smoke`, `sweep_0.5b` (10 runs: Dirichlet 0.5 and one-category splits × naive / FFA / FLoRA / full, a centralized reference, FLoRA with ranks 4/8/16), `headline_1.5b` (15 runs: one-category × 4 methods × 3 seeds plus centralized × 3, 50 rounds): Dolly-15k, 24 clients, cohort 8, `K = 6`, rank 16. `headline_es` ([headline_1.5b_es.yaml](../experiments/e10/headline_1.5b_es.yaml), run name prefix `e10hv`): the same headline with 20 rounds, evaluated every round on a validation split (100 samples per category, disjoint from the client shards and the test set), reporting test perplexity at the round with the best validation perplexity.
- `flat`: [flat_grid.yaml](../experiments/e10/flat_grid.yaml), 6 text domains, naive / FFA / FLoRA / full / local at rank 8, naive and FFA also at 4 and 16, 2 seeds (18 runs).
- `deploy`: [deploy.yaml](../experiments/e10/deploy.yaml), 20 FFA-LoRA rounds through 3 Raft replicas and the blob store, 4 clients (math, code, medical, news) sharing one GPU under the lock, then the emulated twin. `deploy_smoke`: the same path with a tiny random model on CPU.

**Run.** `python -m dfl.exp E10 --variant sweep_0.5b` (`smoke`, `headline_1.5b`, `headline_es`, `flat`, `deploy`, `deploy_smoke`). On the GPU server they run in the two lanes of [gpu_e10.sh](../scripts/server/gpu_e10.sh).

**Expect.** Naive worst under the one-category split (largest aggregation error), FFA and FLoRA close to centralized, full the most bytes by orders of magnitude; deployed adapter bit-identical to the emulated one (`analysis/e10.py deployed`). The pre-merge deployed gate on the `deploy-mode` branch was bit-identical with every checker green.

**Result, (a) 1.5B headline with early stopping (`headline_es`, runs `e10hv*`; `e10hv_ppl.png`, `e10hv_comm.png`, `e10hv_summary.csv`).** Test perplexity at the best-validation round, mean of 3 seeds, against 5.82 for the base model: full fine-tuning 5.54, naive LoRA 5.56, FLoRA 5.58, FFA-LoRA 5.59 (worst category 10.73 to 10.85 against 11.0), best round about 7 of 20. Every federated rule beats the base by 4 to 5%, and the four end within 0.05 of each other, so the ranking among them is not significant. Bytes decide: per round, FFA-LoRA uploads 165 MB, naive LoRA and FLoRA 295 MB (FLoRA's download is 2.4 GB, because the stacked adapter grows with the cohort), and full fine-tuning 24.7 GB in each direction, 84× naive and 150× FFA; over the run that is 6.6 / 11.8 / 53 / 988 GB. Naive LoRA's aggregation error is about 0.6%. The centralized LoRA reference (IID) is best after round 1 (5.76) and over-trains after that (8.0 at round 20), because it takes local_steps × cohort steps per round with a persistent optimizer, so it is not an upper bound. On 0.5B the byte ratios are the same (78 MB, 141 MB, 7.9 GB).

*Superseded: the 50-round headline (`headline_1.5b`, runs `e10h*`).* Held-out perplexity fell for every federated rule until the first evaluation (round 9) and then rose, so by round 49 every rule was 10 to 18% *above* the base model (the small per-category Dolly shards were memorized). Its round-49 order (FLoRA and FFA best, full worst) was the order in which the rules over-train, not a ranking, which is why the headline was rerun with a validation split.

**Result, (b) flat-adapter grid (final).** Mean held-out perplexity over the 6 domains, from 11.08 before training:

| rule (rank) | perplexity | MB per round | s per round |
|---|---|---|---|
| naive (4 / 8 / 16) | 8.82 / 8.71 / 8.67 | 26 / 52 / 104 | 5 to 7 |
| FFA (4 / 8 / 16) | 9.49 / 9.14 / 8.86 | 9 / 19 / 38 | 5 to 6 |
| FLoRA (8) | 8.85 | 182 | 5.3 |
| full fine-tuning | 8.89 | 23,714 | 58 |
| local only (8) | 8.84 on its own domain, 12.62 on the others | 0 | 5.8 |

Here the federated adapters do help: every rule beats the base model by 20 to 22% (FFA at rank 4: 14%), and the federation is what makes a client's model work on the *other* five domains (local-only is as good on its own domain but 14% worse than the base on the rest). FFA needs a higher rank for the same perplexity, since it trains only B, but even at rank 16 it sends a third of naive LoRA's bytes at rank 8. Full fine-tuning is no better and costs 450× the bytes of naive LoRA at rank 8 and 10× the time per round.

**Result, deployed gate (final, 19 Nov).** 20 FFA-LoRA rounds through the 3-replica Raft control plane and the blob store, 4 client processes sharing one 8 GB GPU. Mean held-out perplexity over the 4 domains falls from 9.87 to 7.95, every checker passes (C1 to C6, C10: one term, 80 accepted updates, 20 rounds recomputed bit for bit, 3 replicas agreeing on all 20 model hashes), and **the deployed adapter is bit-identical to the emulated one** (same SHA-256): E0's guarantee holds for LLM fine-tuning too.

## E11. Async FedBuff versus sync FedAvg

**Question.** Does FedBuff reach a target accuracy sooner than synchronous rounds when some clients are slow?

**Setup.** Emulation: [e11/grid.yaml](../experiments/e11/grid.yaml), 20 clients, 4 five-times and 4 two-times slower, about 600 client updates each for `sync` (cohort 10, `K = 8`, 30 s deadline), `sync_os` (over-selection: cohort 13, `K = 10`, adaptive deadline), `async_b10`, `async_b5`; `clean` and `faulty` profiles and central-DP variants; 3 seeds. Deployed: [e11/deploy_base.yaml](../experiments/e11/deploy_base.yaml), 10 client processes (clients 0 to 1 five-times, 2 to 3 two-times slower), sync vs async, 3 seeds (6 runs), wall clock to accuracy.

**Run.** `python -m dfl.exp E11`, `--variant deploy`.

**Expect.** Same final accuracy, target reached sooner: over-selection helps sync, a smaller buffer helps async; staleness mostly 0 to 2. The stale pre-change runs showed this ordering in emulation and async about 3× faster in wall clock when deployed.

**Result, emulation (final, 3 seeds).**

| | sync | sync, over-selection (13 picked, 10 kept) | FedBuff, buffer 10 | FedBuff, buffer 5 |
|---|---|---|---|---|
| clean: time to 98% (simulated) | 33 s | 26 s | 17 s | 11 s |
| faulty: time to 98% | 177 s | 56 s | 17 s | 13 s |
| faulty: rounds aborted | 5.7 | 77 | 0 | 0 |

Final accuracy is the same everywhere (99.0 to 99.2%). With crashes and slow links, sync FedAvg spends rounds waiting for deadlines and aborts some, over-selection pays with many aborted rounds, and FedBuff does not notice: **10× faster than sync to the same accuracy**. Staleness is mostly 0 to 2, and stale updates are scaled by `1/√(1 + τ)`. With central DP both lose points (sync 96.8%, FedBuff 95.6%).

**Result, deployed (final).** 10 client processes on the SLURM cluster, 4 of them 2 to 5× slower, the same 150 client updates: **async reaches 97% in 14 s against 36 s for sync, and 98% in 23 s against 63 s** (final 98.5 vs 98.2%, whole run 36 s vs 76 s), every checker green including the C3 recompute of the discounted aggregates. One design detail mattered: the staleness discount must scale the *update*, not its aggregation weight; the first version put it in the weight, the weighted average divided it back out whenever the whole buffer was stale, and accuracy oscillated by ±3%. FedBuff is plain mode only (SecAgg needs a synchronous cohort).

## E12. Unlearning a client

**Question.** What does forgetting a client cost, and how close does each method get to retraining?

**Setup.** [e12/grid.yaml](../experiments/e12/grid.yaml), [unlearning.py](../dfl/unlearning.py): 10 clients, `K = 5`, 30 rounds; client 0 holds canaries and joins at round 10 (axes vary the join round, local epochs and FedEraser's `dt`); 3 seeds.

**Run.** `python -m dfl.exp E12`.

**Expect.** Exact rollback equals retraining bit for bit, at the cost of the rounds since joining; FedEraser cheaper and approximate.

**Result (final, default point, merged code).** Membership inference on the canaries gives AUC 0.79 before unlearning.

| Method | MIA AUC | Test accuracy | Client compute vs retrain |
|---|---|---|---|
| full retrain | 0.52 | 99.25% | 1.00 |
| exact rollback | 0.52 | 99.25% | 0.67 |
| FedEraser | 0.52 | 99.16% | 0.17 |

Exact rollback reproduced the retrain bit for bit in 3 of 3 seeds, at two thirds of the cost; FedEraser forgets just as well here at a sixth of the cost and a 0.09-point accuracy cost.

**Result, sweep (final).** One axis at a time around join 10, `E = 2`, `Δt = 2`; 3 seeds each (`e12_variants.png`, `e12_variants.csv`). **Exact rollback equals full retraining bit for bit in every one of the 21 runs.**

- *Join round*: exact rollback re-executes only the rounds after the join, so its cost falls from 0.83 of a retrain (join 5) to 0.33 (join 20). Canaries seen for fewer rounds are memorized less (MIA AUC 0.80 at join 5, 0.67 at join 20).
- *Local epochs*: memorization grows with local work (MIA AUC 0.69 at `E = 1`, 0.89 at `E = 4`), and every method still forgets down to 0.51 to 0.53.
- *FedEraser's interval `Δt`*: storing every round (`Δt = 1`) costs 0.33 of a retrain and 91 MB of stored updates; every 4th round costs 0.08 and 23 MB, with the same MIA AUC (0.52) and at most 0.1 points of accuracy.

## E13. Update compression

**Question.** How much uplink traffic can compression save, and what does error feedback buy back? Does the same hold for gossip?

**Setup.** `cifar` (default): [e13/compress.yaml](../experiments/e13/compress.yaml), CIFAR-10, `N = 100`, cohort 20, Dirichlet 0.5, 300 rounds; none, top-k at 10 / 1 / 0.1%, rand-k 1%, QSGD 2 / 4 / 8 bits, sign, each with and without EF where meaningful; 3 seeds (48 runs). `gossip`: [compress_gossip.yaml](../experiments/e13/compress_gossip.yaml), the same compressors on CHOCO-gossip, 16 nodes on a torus, 300 steps, plus a `γ` sweep for top-k 1% (36 runs). `mnist`: [mnist_grid.yaml](../experiments/e13/mnist_grid.yaml), the McMahan CNN, 10 clients, 5 per round, 30 rounds, 8 methods including `q8` (24 runs).

**Run.** `python -m dfl.exp E13` (`--variant gossip`, `--variant mnist`).

**Expect.** Sparsification with error feedback on the Pareto front (top-10% nearly free, top-1% a small cost for 50×); EF matters most at low density; low-bit QSGD needs the contraction form with EF. (A stale MNIST table from the `deploy-mode` branch's earlier compressor showed top-1% + EF at 50× within 0.1 points of float32.)

**Result, MNIST uplink (final, 3 seeds).**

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

**Result, CIFAR-10 uplink (final; float32 73.9%).**

- 8-bit QSGD (3.5×) and 4-bit QSGD (6.3×) lose nothing; top-10% with EF loses 0.5 points at 7.6×; scaled sign with EF loses 0.5 points at 32× and reaches the target accuracy with the fewest bytes of all (65 MB against 1.45 GB uncompressed, 22× less).
- Top-1% with EF costs 4.8 points at 50× (69.2%), top-0.1% 15 points at 500×.
- **Error feedback helps biased compressors and hurts unbiased ones.** It is essential for top-k (top-1%: 69.2% with, 61.9% without; top-0.1%: 59.0 vs 44.6%) and helps sign (73.4 vs 72.2%), but rand-1% drops from 64.0 to 47.7% with it, and 2-bit QSGD from 73.6 to 69.4%. An unbiased compressor's error is zero-mean noise; feeding it back adds variance instead of removing bias.

**Result, CHOCO-gossip (final; 16 nodes on a torus, 300 steps, float32 64.9%).** 8-bit QSGD is free (64.8% at 3.5×), top-10% costs 1 point at 7.6×, sign 1.6 points at 32×, top-1% 2.6 points at 50×; rand-1% (55.3%) and top-0.1% (53.2%) fall off. The step size `γ` matters as much as the compressor: for top-1%, `γ = 0.05` gives 62.2%, `0.02` 59.4%, `0.1` 61.4% and `0.2` 56.3%, with consensus distance 6 at the best `γ` against 166 at `γ = 0.2`.

These compressors are plain mode only: top-k and QSGD break the dense fixed-point vectors SecAgg masks, and the validator rejects the combination.

## E14. Gossip learning and SWIM

**Question.** Without a coordinator, how do topology, churn and failure detection affect accuracy, messages and agreement?

**Setup** (chapter [04](04-extensions.md), 4.3).

- `topo`: [e14/topo.yaml](../experiments/e14/topo.yaml), D-PSGD on CIFAR-10, Dirichlet 0.5, `N ∈ {16, 64, 256}`, ring / torus / 4-regular / exponential / complete, 300 steps of 5 local steps, plus AD-PSGD on two topologies; 3 seeds.
- `churn`: [e14/churn.yaml](../experiments/e14/churn.yaml), `N = 64`, 3 topologies × no/low/high churn × detection delay 0 or 3 steps (54 runs), plus the SWIM simulator.
- `swim`: the SWIM simulator alone: 16 to 256 members, message loss 0 to 30%, churn, suspicion timeout 3 or 6 s, 5 seeds (900 simulations).
- `crash`: [e14/crash.yaml](../experiments/e14/crash.yaml), 16 MNIST nodes on a torus, nodes 2, 7, 12 crash at step 15; detection instant / 2 steps (SWIM) / 4 steps (SWIM under loss) / never × stale-model mixing vs timeout (24 runs).

**Run.** `python -m dfl.exp E14` (`--variant churn`, `swim`, `crash`).

**Expect.** Consensus distance and accuracy track the spectral gap: rings degrade as `N` grows, random-regular and exponential graphs do not; churn costs little with fast detection; SWIM detection time is about the suspicion timeout plus a probing cycle, with false positives rising under heavy loss; in the crash study, mixing a dead neighbour's stale model hurts more the longer detection takes.

**Result, gossip (final, 3 seeds).**

- **The spectral gap predicts consensus, not much else.** Final consensus distance falls with the gap of the mixing matrix (`n = 64`: ring, gap 0.003, distance 6.1; torus 0.12, 0.11; exponential 0.33, 0.018; complete 0). Accuracy of the mean model barely moves (64 to 66% for every topology up to `n = 256`) until the gap is tiny: the ring falls to 63.5% at `n = 64` and 56.9% at `n = 256`, where it never reaches the target. The per-node models are where poor mixing shows (ring, `n = 256`: 49%).
- **The exponential graph is the sweet spot**: it matches the complete graph (66.2 vs 66.0% at `n = 256`) with 17× fewer messages and bytes per node (4,500 vs 76,500 messages over the run).
- **Asynchronous gossip** (AD-PSGD, `n = 64`) costs 1 to 3 points against synchronous (ring 62.4 vs 63.5%, exponential 63.2 vs 65.9%) for the same number of messages.
- **Churn barely matters** with rewiring on: up to 5% of the nodes leaving and 20% re-joining per step changes accuracy by at most 0.5 points, with or without a 3-step detection delay.
- **Crashes** (3 of 16 nodes at step 15): every detection delay and both policies end at 98.5 to 98.8% on MNIST; never detecting with stale mixing is the worst, by only 0.35 points. The expected effect exists but is small.

**Result, SWIM (final, 5 seeds).** Detection time is the suspicion timeout plus about 2 s (4.5 to 5.3 s with a 3 s timeout, 7.5 to 8.2 s with 6 s), **independent of group size**, and each member sends a constant 2 messages per second whatever `N` is. Every crash under churn (2 and 10 crashes per minute) was detected. False deaths are zero up to 1% message loss; at 5% loss a 3 s timeout gives 1 to 2 false deaths per member-hour and a 6 s timeout almost none; at 20% loss and above SWIM breaks down (30 to 350 per member-hour), and the faster "detection" there is false suspicion.

---

## 6.2 Caveats that apply to everything

- **MNIST is too easy.** Accuracy near 99% leaves no room to separate methods; CIFAR-10 and FEMNIST are the real tests.
- **Seed spread.** Report ranges; a difference inside the spread (E2 on MNIST) is not a finding.
- **Simulated vs real time.** E4 and emulated E11 use the simulated clock; deployed runs use wall clock.
- **Degenerate configurations look like results.** Always report the quantity that explains them (poisoned groups in E6, `krum_guarantee` in E8).
- **Safe is not live.** A stalled run (E4) is correct but useless; report both.
- **Failover times are a configuration** (the 1 to 2 s election timeout), not a property of Raft.

## 6.3 What the original proposal got wrong, and how the project resolved it

The October writeup ([DFL_Writeup.pdf](../DFL_Writeup.pdf)) is a sound design; these are its logical gaps and what was done about each.

| Issue in the writeup | Resolution |
|---|---|
| "Seven round phases", while the figure draws seven states, the code has six phases and eight failpoints | one taxonomy: eight injection points, two of them SecAgg-only (chapter 02, 2.7 and 2.10) |
| Robust aggregation across SecAgg groups, without noticing that grouping amplifies poisoning to `1 − (1 − f)^g` | formula stated up front; E6 framed as a prediction; poisoned groups logged; CIFAR rerun with enough groups |
| Krum listed without its condition `n > 2f + 2` | `krum_guarantee` logged per round |
| FLTrust listed without its clean-root-data assumption | assumption stated; root set carved from the test set |
| Eq. (1) weights by `n_k`, impossible on masked updates | clients pre-scale by `n_k / 65536` and send the weight; the server checks it |
| "Bonawitz et al." without saying which threat model | named "semi-honest Bonawitz"; no signatures or consistency round |
| Distributed DP sized for `K` "never weakens ε" | true, but over-noises 1.43× in variance when all survive; stated beside E9 |
| Blob store failure model missing (effective write quorum 1) | anti-entropy re-replication added; the remaining gap stated |
| Raft "snapshots" | cut; stated out of scope, with membership changes and pre-vote (the integration run measures what the missing pre-vote costs: 7 of 23 leader changes) |
| SecAgg takeover during key exchange | not re-keyed: such rounds abort (E5, integration run) |
| Round rule "commits iff ≥ K by the deadline" | the single extension and early close are documented |
| "Within quantization error" for emulation vs deployment | bit-identical, with its scope (E0, and the E10 deployed gate) |
| Same seed ⇒ same model (C10) under any faults | holds only for runs with identical round membership; fails across runs with timing faults (WS0 gate) |
| "No cluster needed", Docker and `tc netem` | userspace chaos proxy (no root), SLURM cluster and GPU server; Docker optional |
| "95% of centralized accuracy" | trivial on MNIST; tied to CIFAR-10 and FEMNIST |
| LoRA on a "GPT-2 class" model | Qwen2.5-0.5B and 1.5B |
| E13 "gossip and compression" as one experiment | split into E13 (compression) and E14 (gossip and SWIM) |

Every goal and experiment of the writeup was delivered. Its expected results against what was found (REPORT.md, Appendix C):

| The writeup expected | Found |
|---|---|
| FedAvg on IID reaches 95% of centralized; the gap widens as α falls | yes: 99.97% (MNIST) and 97.5% (CIFAR-10) of centralized; up to 13.5 points lost under two-class skew (E1) |
| sample weighting and FedProx partly close the gap | no: neither changes accuracy beyond the seed spread (E2) |
| bytes per round = 2·P·b·\|S\|; more local epochs buy fewer rounds | exactly; 4× fewer rounds on IID, much less under skew (E1, E3) |
| deadlines with minimum participation keep rounds committing under a 5× straggler | yes while `K` leaves slack (`K ≤ 14` of 20); at `K = 18` rounds abort and one seed stalls (E4) |
| failover in every phase: zero duplicates, identical result hashes | yes: 80 of 80 runs pass C1 to C9; bit-identical in all plain runs; SecAgg kills during key exchange abort the round (E5) |
| masked sums equal plain sums; SecAgg cost linear, SecAgg+ logarithmic | yes: slopes 1.04 vs 0.20 in `n`; SecAgg+ pays with aborts above 10% dropout (E7) |
| robust aggregators cut backdoors at a clean-accuracy cost; the adaptive attacker beats some | yes, and on CIFAR-10 only Krum and Multi-Krum resist; ALIE hurts robust rules more than FedAvg (E8) |
| DP is useful only with hundreds of clients per round | yes: 100 per round keeps MNIST at 96.7% at ε = 5.7; with 20 per round the same noise leaves 53% (E9) |
| federated LoRA cuts bytes per round by orders of magnitude | 150× (FFA-LoRA vs full, 1.5B) and 450× (naive LoRA vs full, flat adapters) (E10) |
