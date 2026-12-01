# Live demonstration runbook: five acts (and an optional sixth)

Each act starts the dashboard, launches the run with `DFL_OBS_ADDR` pointing at it, injects a chaos scenario,
and ends with the post-run checkers (`python -m dfl.checkers.post`) and the dashboard's live checkers printed
as one table and one banner: a green `ALL CHECKERS GREEN` or a red `NOT GREEN: <which>`. Everything is driven by
`scripts/demo/demo.py`; the `.ps1` / `.sh` files only pick the venv Python.

| Act | Script | Chaos | Required green | Mode |
|---|---|---|---|---|
| 1 | `act1_equivalence` | none | C1-C6, same final model hash | emulation, then 3 replicas |
| 2 | `act2_leader_kill` | `experiments/chaos/demo_leader_phases.yaml` | C1, C2, C4, no round lost | 3 replicas |
| 3 | `act3_secagg_dropout` | `demo_secagg_failover.yaml` + a client dying after sharing keys | C1, C2, C3, C4, C7, C9 | 3 replicas, SecAgg+ |
| 4 | `act4_byzantine` | backdoor attackers (no Raft) | ASR table flips with g | emulation |
| 4 (`--deployed`) | `act4_byzantine --deployed` | `demo_byzantine.yaml` (`byzantine` event: 20% backdoor from round 2) | C1, C2, C4, grouped median cuts ASR | 3 replicas, FedAvg then median over SecAgg groups of 2 |
| 5 | `act5_mixed_chaos` | `demo_mixed.yaml` on `--hosts 3` | C1, C2, C4, C5, C6 | 3 replicas on 3 loopback hosts |
| 6 (optional) | `demo.py act6` | none | C1, C2, C4 | 3 replicas, deployed FedLoRA (GPU) |

## Before the talk (once)

```powershell
.\.venv\Scripts\python scripts\gen_proto.py            # only if dfl/proto/*_pb2.py are missing
.\.venv\Scripts\python scripts\demo\demo.py prepare     # the checkpoint every act starts from (about 1 min)
.\scripts\demo\act2_leader_kill.ps1 -Rounds 3 -Clients 4 --no-pause --no-browser --hold 1   # 1-minute smoke test
.\scripts\demo\record.ps1 -Act all                     # the recorded backup, see below (about 10-15 min)
```

`prepare` trains the demo model (small CNN, MNIST) for 5 emulated rounds and saves
`datasets/checkpoints/demo_small_cnn.safetensors`; every act then passes `init.model_path=<it>`, so accuracy is meaningful
from round 1 (a few percent short of converged instead of 10%). `--no-checkpoint` (or `DEMO_NO_CHECKPOINT=1`) starts from
the seeded init; without a checkpoint the acts run anyway and say so. Act 1 still compares hashes: both modes start from the
same file.

Close anything on ports 8080 and 7900 (the scripts search upwards for a free one and print the URL they got).
Keep the laptop on mains power and the Windows power mode on "Best performance": the rounds are CPU bound and the
5-client runs start up to 9 processes plus the dashboard. Do not run two acts at once.

## Running an act

```powershell
.\scripts\demo\act2_leader_kill.ps1                      # laptop sizes, opens the browser, pauses at the talking points
.\scripts\demo\act2_leader_kill.ps1 -Rounds 10 -Clients 8
.\scripts\demo\act2_leader_kill.ps1 -Profile cluster     # bigger numbers, still this machine's loopback
$env:DEMO_ROUNDS=12; $env:DEMO_CLIENTS=8; .\scripts\demo\act5_mixed_chaos.ps1
```

```bash
scripts/demo/act2_leader_kill.sh --rounds 10 --clients 8          # Git Bash / Linux / macOS
DEMO_PROFILE=cluster scripts/demo/act5_mixed_chaos.sh
```

Parameters (flag or environment variable): `--rounds` / `DEMO_ROUNDS`, `--clients` / `DEMO_CLIENTS`, `--k` / `DEMO_K`
(min participants), `--replicas` / `DEMO_REPLICAS` (3), `--seed` / `DEMO_SEED`, `--profile` / `DEMO_PROFILE`
(`laptop` | `cluster`), `--dash-port` / `DEMO_DASH_PORT` (8080), `--obs-port` / `DEMO_OBS_PORT` (7900),
`--no-pause` / `DEMO_NO_PAUSE=1` (no ENTER prompts; also automatic when stdin is not a terminal),
`--no-browser`, `--no-dashboard`, `--hold SECONDS` (keep the dashboard up after the verdict instead of waiting for ENTER),
`--extra key=value ...` / `DEMO_EXTRA` (any config override, for example `train.model=cifar_cnn`),
act 4: `--groups 1,5`, `--defenses "median trimmed"`, `--dashboard`, `--deployed` / `DEMO_ACT4_DEPLOYED=1`;
act 6: `--smoke` (the offline tiny model); `--no-checkpoint`; `prepare --prepare-rounds N`.
Defaults (rounds, clients): laptop 5/5, 6/5, 5/6, 10/20, 8/6, act 4 deployed 8/10, act 6 2/4; cluster 20/10, 30/20,
20/20, 30/100, 40/20, act 4 deployed 20/40, act 6 4/4.
Real multiple nodes: use `scripts/slurm/deploy.sbatch` with the same scenario files
(`experiments/chaos/demo_*.yaml`) and `experiments/demo/*.yaml`; `demo.py` itself only drives loopback.

Ctrl+C stops the run, its agents and every child process (the launcher kills its process tree) and the dashboard.
The script prints the run directory at the end (and the path of every log: `runs/_demo/<act>/*.log`,
node logs in `runs/_procs/<stamp>/logs/`). Summary of the last run: `runs/_demo/<act>_last.json`.

Exit code: 0 green, 1 red, 2 the run itself did not start or finish.

## Dashboard: what to point at

Open the URL printed at the start (default http://127.0.0.1:8080/). Sections: cluster grid (one tile per process,
role, term), round timeline per phase with the chaos overlay (injected faults as bars), accuracy curve, and the
checker board (L-C1 ... L-C9 and the liveness monitors L-leaderless, L-commit-gap, L-abort-rate, L-recovery).
With an attack in the run config the client chips of the attackers carry a purple warning mark (filled once the attack
round is reached), a "Backdoor ASR" tile appears, and the accuracy charts add the ASR as a dashed purple line with a
dashed marker at the attack's first round.
Checkers turn red the moment a violation is seen and stay red. `inconclusive` means "not enough events yet", not failure.

## Act 1: emulation equals deployment (about 1.5 min on the laptop profile)

Talking points: same config, same seed. The emulation is the in-process reference; the deployment is 3 Raft
replicas, 2 blob nodes and the clients as separate OS processes over gRPC, every link through a chaos proxy. The aggregation
uses fixed-point integers and the batch order comes from `(seed, client, round)`, so the model must be bit-identical.
Audience sees: emulation log lines, then the dashboard filling (3 coordinators, 1 leader, accuracy rising round by round).
Expected: C1-C6 pass, `hash pass`, final lines show the same sha256 for both modes. C7, C8, C9 are `n/a` (no SecAgg).
Caveat to say out loud if asked: bit-identity needs the same hardware and the same intra-op thread count. Deployed clients
call `torch.set_num_threads(cpu // (n+1))`, so the script runs the emulation with `OMP_NUM_THREADS` set to that value;
with a different thread count the hashes differ in the last bits (validated: 16 threads gave a different hash, 3 threads
matched). The full-size E0 result (3 seeds, 20 rounds, MNIST CNN) is in `figures/e0_summary.csv`.

## Act 2: kill the leader in different phases (about 1 min)

Chaos (`demo_leader_phases.yaml`): failpoint `after_open` in round 1 (leader exits itself right after opening the round),
an external hard kill at the opening of round 2, failpoint `collecting` in round 3, `after_committed` in round 5 (only
with >= 6 rounds). Agents restart the dead replica from disk after 3 s.
Audience sees: leader tile turns red, `term` increments on another replica, "took over round N in phase collecting"
with k updates already accepted, the round continues and commits, the chaos overlay marks each fault, L-recovery counts
"faults, recovered". The script then prints the story (leader changes and takeovers) and the checkers.
Expected: C1 "N terms, one leader each", C2 "every accepted update counted once", C4 "3 replicas agree on N committed
model hashes", `rounds: N of N committed (none lost)`, L-leaderless / L-recovery pass. Validated run: 4 rounds, 3 leader
changes, all green.

## Act 3: SecAgg+ with a dropout and a leader kill during unmasking (about 2 min)

Opener (the script prints the path and pauses): `figures/e9_inversion.png` from E9. The server is the threat: a plain FedSGD
update inverts back to the training digit, a DP-noised one to noise, and even a SecAgg sum leaks at one SGD step from
init. So the server must only ever see sums, which is what SecAgg gives, and the rest of the act shows it survives faults.

Config `experiments/demo/secagg.yaml`: `secagg.enabled`, `secagg.plus.enabled`, and `sim.sa_drop_after_share={2: 1}`
(client index 2 exits after sending its key shares in round 1). Scenario `demo_secagg_failover.yaml`: failpoints
`unmasking` in round 1 (leader exits right after sending the unmask requests) and `keys` in round 3 (needs >= 4 rounds).
Talking points: the dropped client's pairwise masks do not cancel, so the survivors reveal its Shamir shares and the leader
rebuilds them; the survivor set goes through Raft first (C9), a new leader must ask again from committed state, and a
client never reveals both share types for one peer (C7). The masked sum stays correct: C3 recomputes every committed
round (`new model = base + lr * result`) bit-exactly, and C8 (masked sum = plain sum) is `n/a` in a deployment because the plain
inputs are never logged; `--secagg-tests` appends `tests/test_secagg.py` and `tests/test_secagg_plus.py` as that proof.
Audience sees: `c002 crash_after_share`, a leaderless gap, the new leader taking over round 1 in phase `survivors_committed`,
then the round commits with the 3 survivors.
Expected: C1, C2, C3, C4, C7, C9 pass (`C7: N reveals, never both types; 0 refusals`, `C9: unmask requests all after their
survivor sets committed`). Validated run: all green, 3 of 3 rounds.
Not observable in this scenario: a `reveal_refused` event (a refused double reveal). It only occurs when a new leader asks for
the other share type about the same peer, which the leader's committed-state logic avoids, so C7 reports `0 refusals`. If
asked, point at the unit tests and at `RevealStore`.

## Act 4: Byzantine clients against group size, emulation (about 2-4 min, GPU if present)

20 clients (laptop profile), 20% backdoor attackers boosted x3, Dirichlet(0.5) split, 10 rounds. Runs FedAvg, then median at
g = 1 and g = 5 (`--defenses "median trimmed"` and `--groups 1,5,10` for more). g is the SecAgg group size: the server only sees group
sums, so the robust rule runs across groups and a group is poisoned with probability `1 - (1-f)^g` (20% at g = 1,
67% at g = 5; with 20 clients g = 5 leaves 4 groups).
A dashboard is not meaningful here: emulation has no Raft cluster, no chaos and no checkers, so by default the dashboard is
not started (`--dashboard` shows only the accuracy curves). The output is a compact table: defense, g, groups, predicted
poisoned groups, clean accuracy, ASR; plus the result check "robust rule cuts ASR at g=1" and "loses protection at the
larger g". Reference result (E6, 20 rounds, 3 seeds): FedAvg ASR 99.98%, median g=1 1.5%, median g=5 99.9%.
The post-run checkers C1-C9 do not apply (no deployment); the banner is green when the ASR pattern is reproduced.
Short runs may not reproduce it: use at least the default 10 rounds.

## Act 4, deployed: Byzantine client processes, FedAvg vs grouped median (about 4-6 min)

`demo.py act4 --deployed`: config `experiments/demo/byz_deploy.yaml` (10 clients, Dirichlet(0.5), K = 5, 8 rounds, from the
checkpoint) under the scenario `experiments/chaos/demo_byzantine.yaml`, whose `byzantine` event the planner compiles into
`attack.*` of every process (backdoor, 20% of the clients by the seeded pick, boost x3, from round 2). Two deployments with a
fresh dashboard each: FedAvg, then `aggregation.aggregator=median secagg.enabled=true secagg.group_size=2` (the coordinate
median across the sums of 5 SecAgg groups). The coordinator logs the backdoor success rate (`asr`, triggered test images
classified as the target) in every metrics row.
Audience sees: the two attacker chips marked, clean accuracy holding while the purple ASR line climbs after the marker
(FedAvg), then the same attack with ASR staying low (median). The script prints both final ASRs and clean accuracies.
Expected: C1, C2, C4 pass, and the row `asr: grouped median cuts ASR`. Where it breaks (larger groups, the adaptive
attacker) is the emulated act 4 and E6 / E8. **Not yet run end to end** after the merge.

## Act 6 (optional, GPU laptops): federated LoRA (about 3-5 min plus model load)

`demo.py act6`: `experiments/e10/deploy.yaml` (FFA-LoRA on Qwen2.5-0.5B, 4 clients, one text domain each, sharing the GPU
under a file lock) for 2 rounds through Raft and the blob store, then one prompt per domain answered by the base model and
by the federated adapter. Needs the `llm` extra and the model and domains cached once (with internet):
`python -m dfl.fedlora.run_flat --config experiments/e10/deploy.yaml --prefetch`. `--smoke` runs
`experiments/e10/deploy_smoke.yaml` instead (tiny random Qwen2, synthetic domains, CPU, offline; the prompts are then noise).
Talking points: an adapter is about 1.6 MB per round against 2 GB for the full model; the coordinators never load the LLM.
**Not yet run end to end** after the merge.

## Act 5: mixed chaos on three loopback hosts (about 3 min)

`--hosts 3` puts roles on 127.0.0.1, .2 and .3 with one agent each, so a partition isolates a whole node (both directions).
`demo_mixed.yaml`: baseline 5 ms delay on every link; round 1 slow lossy client uplinks (120 ms, 20 Mbit/s, 0.5% loss, 25 s);
round 2 leader's node blackholed 8 s; round 3 a random client killed and restarted after 5 s; round 4 a follower frozen 6 s;
round 6 leader partition with RST for 5 s; round 7 heal. Events past the last round simply do not fire.
Audience sees: the chaos overlay filling up, term bump after the partition, a client tile flashing, round times
stretching, aborted-round counter possibly nonzero (a round that missed its deadline is retried; commits still equal rounds).
Expected: C1, C2, C4, C5, C6 pass, `N of N rounds committed`. `L-recovery` can read `inconclusive` if the run ends while the
last fault is still active (short runs; with the default 8 rounds the heal at round 7 clears it). Validated run (4 rounds, 4 clients): all green.

## Recorded backup

```powershell
.\scripts\demo\record.ps1 -Act 2        # or -Act all; headless (no pauses, no dashboard), the same run
.\scripts\demo\record.ps1 -Replay 2 -Speed 5
```

```bash
scripts/demo/record.sh --act all
scripts/demo/record.sh --replay 2 --speed 5
```

`record` runs the act with the normal sizes, copies the final run directory to `runs/_demo/backup/actN/<run>/` together with
`report.txt` (the verdict table exactly as printed) and `backup.json`, and replays the run headlessly through the collector to
make sure it replays. `replay` prints the saved verdict and starts
`python -m dfl.obs.dashboard --replay runs/_demo/backup/actN/<run> --speed N`, so the audience sees the same dashboard with
real recorded events (the post-run checkers were already run, their table is the printed report). Act 4 saves its six or so
emulation runs and the table; its replay is the table only. Each backup is about 20 MB (act 5 and act 3 a bit more).
Record before the talk on the same laptop, and re-record after any code change.

When to switch: a red banner or a run that does not start (exit 2) is a real result: say so, show the failing check, then
switch. Ports in use or the browser not opening are not reasons: use the printed URL. If the laptop stalls, press Ctrl+C
(the script cleans up), then replay. Say clearly that it is a recording.

## Timings (laptop, CPU clients, observed with the validation runs)

| Act | Recorded 1 Dec 2026 (laptop, CPU clients, current code) | Wall time incl. start/stop |
|---|---|---|
| 1 | green, emulation and deployment bit-identical | about 1 min |
| 2 | green, leader killed in 4 phases, no round lost | about 1 min |
| 3 | green, SecAgg+ with a dropout and a leader kill during unmasking | about 1.3 min |
| 4 deployed | green, FedAvg ASR 99.8% vs grouped median | about 3 min (two runs) |
| 5 | green, mixed chaos on 3 loopback hosts | about 1.5 min |
| 6 | green (19 Nov backup; GPU) | 3-5 min plus model load |

A round is 3 to 8 s here (`train.max_local_steps=40`, `small_cnn`, deadline 20 s); at cluster sizes the deadline of 20 s
may need raising: `--extra round.deadline.fixed_s=60`.

## Validation status

1 December 2026, on the final code: `demo.py prepare` (checkpoint, 98.3% test accuracy), then `demo.py record`
for acts 1, 2, 3, 5 and `record act4 --deployed`: all five green (act 1 bit-identical between emulation and
deployment), backups in `runs/_demo/backup/actN` (`backup.json` holds the date and run id). Act 6 (FedLoRA, GPU)
was recorded green on 19 November. The two-laptop LAN flow (`dfl.deploy.lan`, with the live dashboard on machine A)
was rehearsed on loopback hosts the same day: every checker green. See `DEMO_GUIDE.md` for the full runbook.
