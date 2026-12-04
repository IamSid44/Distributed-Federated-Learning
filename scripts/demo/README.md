# Demo: five acts (and an optional sixth)

Each act starts the live dashboard, launches a run that streams events to it, injects a chaos scenario, and ends with
the post-run checkers (`python -m dfl.checkers.post`) and the dashboard's live checkers printed as one table and a
banner: `ALL CHECKERS GREEN` or `NOT GREEN: <which>`. Everything is driven by `scripts/demo/demo.py`; the `.ps1` / `.sh`
wrappers only pick the venv's Python. Everything runs on one machine over loopback.

| Act | Script | What it shows | Chaos | Must pass |
|---|---|---|---|---|
| 1 | `act1_equivalence` | emulation and deployment give the same model | none | C1-C6, same final model hash |
| 2 | `act2_leader_kill` | the leader dies in different phases; no round is lost | `demo_leader_phases.yaml` | C1, C2, C4 |
| 3 | `act3_secagg_dropout` | SecAgg+ survives a client dropout and a leader kill during unmasking | `demo_secagg_failover.yaml` | C1-C4, C7, C9 |
| 4 | `act4_byzantine` | robust aggregation against a backdoor, by SecAgg group size (emulation) | backdoor attackers | ASR drops at g = 1, returns at g = 5 |
| 4 | `act4_byzantine --deployed` | the same with real client processes: FedAvg vs grouped median | `demo_byzantine.yaml` | C1, C2, C4, lower ASR with median |
| 5 | `act5_mixed_chaos` | delays, loss, partitions, kills and pauses on three loopback hosts | `demo_mixed.yaml` | C1, C2, C4, C5, C6 |
| 6 | `demo.py act6` | federated LoRA through Raft and the blob store (GPU) | none | C1, C2, C4 |

## Setup (once)

```bash
python scripts/gen_proto.py               # if dfl/proto/*_pb2.py are missing
python scripts/demo/demo.py prepare       # trains the checkpoint every act starts from (about 1 min)
```

`prepare` trains a small CNN on MNIST for 5 emulated rounds and saves `datasets/checkpoints/demo_small_cnn.safetensors`.
Every act starts from it (`init.model_path`), so accuracy is meaningful from round 1. `--no-checkpoint` (or
`DEMO_NO_CHECKPOINT=1`) starts from the seeded init instead.

The acts are CPU bound and start up to 9 processes plus the dashboard: run one at a time.

## Running an act

```bash
python scripts/demo/demo.py act2                          # or scripts/demo/act2_leader_kill.sh / .ps1
scripts/demo/act2_leader_kill.sh --rounds 10 --clients 8
DEMO_PROFILE=cluster scripts/demo/act5_mixed_chaos.sh      # larger sizes, still loopback
python scripts/demo/demo.py all                           # every act in turn
```

Options (flag or environment variable): `--rounds` / `DEMO_ROUNDS`, `--clients` / `DEMO_CLIENTS`, `--k` / `DEMO_K`
(minimum participants), `--replicas` / `DEMO_REPLICAS` (3), `--seed` / `DEMO_SEED`, `--profile` / `DEMO_PROFILE`
(`laptop` | `cluster`), `--dash-port` / `DEMO_DASH_PORT` (8080), `--obs-port` / `DEMO_OBS_PORT` (7900),
`--no-pause` / `DEMO_NO_PAUSE=1` (automatic when stdin is not a terminal), `--no-browser`, `--no-dashboard`,
`--hold SECONDS`, `--extra key=value ...` / `DEMO_EXTRA` (any config override). Act 4: `--groups 1,5`,
`--defenses "median trimmed"`, `--dashboard`, `--deployed`. Act 6: `--smoke` (tiny offline model). If a port is taken the
scripts pick the next free one and print the URL.

Default sizes (rounds/clients), laptop profile: act 1 5/5, act 2 6/5, act 3 5/6, act 4 10/20, act 5 8/6, act 4 deployed
8/10, act 6 2/4. For real multiple nodes, run `scripts/slurm/deploy.sbatch` with the same files
(`experiments/chaos/demo_*.yaml`, `experiments/demo/*.yaml`).

Ctrl+C stops the run, its agents, every child process and the dashboard. The run directory and log paths are printed at
the end (`runs/_demo/<act>/*.log`, node logs in `runs/_procs/<stamp>/logs/`; summary in `runs/_demo/<act>_last.json`).
Exit code: 0 green, 1 red, 2 the run did not start or finish.

## The dashboard

<http://127.0.0.1:8080/> by default: one tile per process (role, term), a per-round phase timeline with the injected faults
overlaid, the accuracy curve, and the live checker board (L-C1 ... L-C9 plus the liveness monitors L-leaderless,
L-commit-gap, L-abort-rate, L-recovery). With attackers in the run, their tiles are marked and a backdoor ASR line is
added. A checker turns red the moment it sees a violation and stays red; `inconclusive` means not enough events yet.

## The acts

**Act 1: emulation equals deployment.** Same config and seed in the in-process emulation and in a deployment (3 Raft
replicas, 2 blob nodes, clients as separate processes over gRPC, every link through a chaos proxy). Fixed-point
aggregation and randomness keyed by `(seed, client, round)` make the final models bit-identical. Bit-identity needs the
same hardware and intra-op thread count, so the script runs the emulation with the clients' `OMP_NUM_THREADS`.

**Act 2: kill the leader.** Failpoint `after_open` in round 1, an external kill at the start of round 2, failpoint
`collecting` in round 3, `after_committed` in round 5 (with at least 6 rounds); the dead replica restarts from disk after
3 s. Watch the term increase on another replica and "took over round N in phase collecting" with the already accepted
updates kept. Expect every round committed and none lost.

**Act 3: SecAgg+ under failure.** Config `experiments/demo/secagg.yaml`: SecAgg+ with client 2 exiting after it shares its
keys in round 1; the leader is killed right after sending the unmask requests (round 1) and during key exchange (round 3).
The survivors reveal the dropped client's shares, the survivor set is committed through Raft before any unmasking (C9),
and no client ever reveals both share types for one peer (C7). C3 recomputes every committed round bit for bit. C8
(masked sum = plain sum) needs the plain inputs, which a deployment never logs: `--secagg-tests` runs
`tests/test_secagg.py` and `tests/test_secagg_plus.py` as that check.

**Act 4: Byzantine clients against group size.** 20 clients, 20% backdoor attackers (update boosted 3×), Dirichlet(0.5),
10 rounds: FedAvg, then median at g = 1 and g = 5. The server only sees SecAgg group sums, so a group is poisoned with
probability `1 - (1 - f)^g` (20% at g = 1, 67% at g = 5). The output is a table of predicted poisoned groups, clean
accuracy and ASR. Reference (E6, 20 rounds, 3 seeds): FedAvg ASR 99.98%, median g = 1 1.5%, median g = 5 99.9%. Use at
least 10 rounds.

**Act 4, deployed.** `experiments/demo/byz_deploy.yaml` under `demo_byzantine.yaml`, whose `byzantine` event turns 20% of
the client processes into backdoor attackers from round 2. Two deployments: FedAvg, then the coordinate median across 5
SecAgg groups (`secagg.group_size=2`). The coordinator logs the ASR every round; expect it to climb under FedAvg and stay
low under the grouped median.

**Act 5: mixed chaos on three hosts.** `--hosts 3` places roles on 127.0.0.1, .2 and .3, so a partition isolates a whole
node. `demo_mixed.yaml`: 5 ms on every link; round 1 slow, lossy client uplinks; round 2 the leader's node blackholed for
8 s; round 3 a client killed and restarted; round 4 a follower frozen for 6 s; round 6 a leader partition; round 7 heal.
A round that misses its deadline is retried, so commits still equal rounds. `L-recovery` can read `inconclusive` if a
short run ends during a fault.

**Act 6: federated LoRA (GPU).** `experiments/e10/deploy.yaml`: FFA-LoRA on Qwen2.5-0.5B, 4 clients with one text domain
each sharing the GPU, 2 rounds through Raft and the blob store, then one prompt per domain answered by the base model and
by the federated adapter. An adapter is about 1.6 MB per round; the coordinators never load the language model. Needs the
`llm` extra and a one-time download: `python -m dfl.fedlora.run_flat --config experiments/e10/deploy.yaml --prefetch`.

## Recording and replay

```bash
scripts/demo/record.sh --act all            # or record.ps1 -Act all; headless, same sizes
scripts/demo/record.sh --replay 2 --speed 5
```

`record` runs an act, copies the run to `runs/_demo/backup/actN/<run>/` with `report.txt` (the verdict table) and
`backup.json`, and can replay it through the dashboard offline
(`python -m dfl.obs.dashboard --replay runs/_demo/backup/actN/<run> --speed N`). Act 4 saves its emulation runs and the
table only. A backup is about 20 MB; re-record after code changes.

On a laptop with CPU clients a round takes 3 to 8 s and each act 1 to 3 minutes (act 4 deployed about 3, act 6 3 to 5
plus model load). At larger sizes raise the deadline: `--extra round.deadline.fixed_s=60`.
