# Distributed Federated Learning

Topic 26 course project: federated learning with a Raft-replicated coordinator,
secure aggregation, differential privacy and Byzantine robustness, built from scratch
(no FL framework), plus federated LoRA fine-tuning of a small language model.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python -m pip install -e ".[dev,llm,dash]"
.\.venv\Scripts\python scripts\gen_proto.py
```

`llm` is only needed for E10 (FedLoRA), `dash` for the live dashboard.

## Run

```powershell
# one federated run in emulation (config + dotted overrides)
python -m dfl.emulation.run --config experiments/e1/iid.yaml seed=1 rounds=20

# centralized baseline with matched epochs
python -m dfl.baselines.centralized --config experiments/e1/centralized.yaml

# any experiment by ID, through experiments/registry.yaml (every E0-E14 and its variants)
python -m dfl.exp --list                              # experiments, variants, run counts
python -m dfl.exp E8 --variant cifar --dry-run        # list the runs without starting anything
python -m dfl.exp E1 --seeds 0 1 2                    # mnist variant: configs, baseline, then the plot
python -m dfl.exp E8 --variant cifar --backend slurm  # print the sbatch array commands (cluster)
python -m dfl.exp E13 [--variant gossip|mnist]        # E13: update compression (FL uplink, CHOCO gossip)
python -m dfl.exp E14 [--variant churn|swim|crash]    # E14: gossip learning, topologies, SWIM membership

# a grid file directly: resumable, shardable, listable; --claim lets several workers share one grid
python -m dfl.grid experiments/e2/grid.yaml --list
python -m dfl.grid experiments/e2/grid.yaml --shard 0/4
python -m dfl.grid experiments/e2/grid.yaml --claim        # on each machine / terminal, same runs/

# privacy (E9): gradient inversion of FedSGD updates; unlearning (E12)
python -m dfl.privacy.inversion
python -m dfl.unlearning --seeds 0 1 2

# deployment on one machine: 2 blob nodes, 3 Raft coordinator replicas, N clients
python -m dfl.deploy.local --config experiments/e1/iid.yaml --replicas 3 rounds=10

# ... with secure aggregation, a client that dies mid-protocol, and leader kills
python -m dfl.deploy.local --config experiments/e1/iid.yaml --replicas 3 secagg.enabled=true `
    "sim.sa_drop_after_share={2: 1}" `
    "chaos.failpoints=[{round: 2, point: keys}, {round: 4, point: unmasking}]"

# ... under a chaos scenario (delays, partitions, kills keyed on time, rounds or phases), then the checkers
python -m dfl.deploy.local --config experiments/e5/base.yaml --replicas 3 `
    --scenario experiments/chaos/leader_kill.yaml rounds=10 clients.n=8
python -m dfl.deploy.local --config experiments/e5/base.yaml --replicas 3 --hosts 3 `
    --scenario experiments/chaos/smoke.yaml name=chaos_smoke rounds=8
python -m dfl.checkers.post runs/<run_id>

# ... with Byzantine client processes: the scenario's `byzantine` event becomes attack.* of every
# process; the coordinator logs the backdoor success rate (asr) per round
python -m dfl.deploy.local --config experiments/demo/byz_deploy.yaml --replicas 3 `
    --scenario experiments/chaos/demo_byzantine.yaml aggregation.aggregator=median `
    secagg.enabled=true secagg.group_size=2

# ... asynchronous FedBuff as real processes (E11 deployed: sync vs async under one straggler profile)
python -m dfl.deploy.local --config experiments/e11/deploy_async.yaml --replicas 3
python -m dfl.deploy.experiments e11 --seeds 0 1 2

# ... federated LoRA (E10 deployed): adapters through Raft and the blob store, one GPU shared by the clients
python -m dfl.fedlora.run_flat --config experiments/e10/deploy.yaml --prefetch    # once, with internet
python -m dfl.deploy.local --config experiments/e10/deploy.yaml --replicas 3
python -m dfl.deploy.local --config experiments/e10/deploy_smoke.yaml --replicas 3  # offline tiny model, CPU

# live dashboard (cluster grid with malicious clients marked, phase timeline with chaos overlay,
# accuracy and backdoor ASR, checker board); runs started with DFL_OBS_ADDR=127.0.0.1:7900 stream into it
python -m dfl.obs.dashboard --listen 127.0.0.1:8080 --ingest 127.0.0.1:7900
python -m dfl.obs.dashboard --replay runs/<run_id> --speed 5            # a finished run

# the live demo: five acts plus an optional sixth (scripts/demo/README.md is the runbook)
python scripts/demo/demo.py prepare           # once: the checkpoint the acts start from
python scripts/demo/demo.py act2              # act1 ... act5, all; act4 --deployed; act6 (FedLoRA, GPU)

# Raft torture harness (randomized partitions, drops, crashes) and the SecAgg cost benchmark
python -m dfl.raft.sim --seeds 10000 --workers 8
python -m dfl.secagg.bench

pytest
```

On Linux / macOS the same commands are wrapped in a `Makefile` (`make help`; for example `make test`,
`make exp ID=E8 ARGS=--dry-run`, `make chaos SCENARIO=experiments/chaos/mixed.yaml`, `make demo ACT=4 ARGS=--deployed`).

### More than one machine

* SLURM cluster (no root: the chaos proxy is a userspace TCP proxy): `scripts/slurm/deploy.sbatch`; grids use
  `array_grid.sbatch`, FedLoRA `e10_gpu.sbatch`, the Raft simulator `raft_sim.sbatch` and the SecAgg benchmark
  `bench.sbatch`. `python -m dfl.exp <ID> --backend slurm` prints the exact commands.
* A few LAN machines, no Docker: `python -m dfl.deploy.lan plan --config experiments/e1/iid.yaml --hosts IP_A IP_B IP_C`
  writes the plan and prints, per machine, the `python -m dfl.deploy.lan prepare` and `python -m dfl.deploy.agent`
  commands, and for machine A the driver (`python -m dfl.deploy.slurm drive`, it is not SLURM specific), the dashboard
  and the collection steps.
* Optional extra, Linux with root (Docker) only, not usable on SLURM: `deploy/docker/` runs the same agents in
  containers with host networking (`make docker-up HOST=<ip>`; see the header of `deploy/docker/compose.yaml`).

Failpoints make the Raft leader exit at an exact point of an exact round:
`before_open`, `after_open`, `keys`, `collecting`, `after_deadline`, `unmasking`,
`after_aggregated`, `after_committed`. Every leader logs a `phase` event at each of them, which chaos
scenarios can wait on (`at_phase: {round: R, phase: P}`). The launcher restarts the dead replica from
its on-disk state.

Every run writes `runs/<run_id>/` with the resolved config, git SHA, split
manifest and hash, per-round metrics (`metrics.jsonl`, `metrics.parquet`) and
the final model hash. Plots are produced only by `analysis/*.py`; committed result figures and summary
tables are in `figures/`.

## Configuration rules worth knowing

`dfl.config.validate` rejects combinations that cannot work, so a bad grid fails before it runs:
compression with SecAgg; FedBuff (`async.enabled`) with robust aggregators, SecAgg or grouping; and a
robust aggregator (median, trimmed mean, Krum, norm clipping, FLTrust: `needs_individual_updates`)
under SecAgg unless `secagg.group_size` splits the cohort into at least two groups (the rule then runs
across group sums, as in E6). Krum logs `krum_guarantee=false` when fewer than `2f + 3` inputs arrive.
Deployment clients train on the CPU by default (`deploy.client_device: cpu`); emulation uses `device`.
FLTrust's clean root set is carved out of the test set, so it never overlaps a client shard.
`init.model_path` starts a run (emulated or deployed) from a saved flat model instead of the seeded init.
Attackers are `attack.clients` (explicit indices) or `attack.fraction` (a seeded pick), from `attack.start_round`.

## Layout

| Path | What |
|---|---|
| `dfl/interfaces/` | The six plugin ABCs and shared types (frozen at `v0.1-interfaces`) |
| `dfl/proto/` | `fl.proto` (client, coordinator, blob store, round log), `raft.proto`, `gossip.proto` (SWIM and model exchange) |
| `dfl/core/` | Round policy: deadline, extension, minimum participation K |
| `dfl/data/` | Datasets (MNIST, CIFAR-10, FEMNIST) and splits (IID, Dirichlet, pathological, quantity, natural) |
| `dfl/plugins/` | Trainers, aggregators, selectors, transforms (DP), attacks, update compression, `modes.py` (emulation / deployment compatibility) |
| `dfl/emulation/` | In-process reference federation, batched (vmap) trainer, FedBuff |
| `dfl/baselines/` | Centralized baseline |
| `dfl/coordinator/` | Round state machine (the replicated state), log interface, gRPC coordinator, SecAgg leader logic |
| `dfl/raft/` | Raft core (pure), torture harness, durable storage, gRPC node |
| `dfl/client/` | Client process: training, fencing, failover, SecAgg client, Byzantine behaviour |
| `dfl/workloads.py` | What deployed clients train and the coordinator evaluates (vision or FedLoRA) |
| `dfl/blobstore/` | Content-addressed, replicated blob nodes |
| `dfl/crypto/`, `dfl/secagg/` | Shamir sharing and primitive wrappers; the Bonawitz protocol, SecAgg+ (`graph.py`, Harary neighbourhoods) and the benchmark |
| `dfl/checkers/` | Post-run safety checkers C1 to C10 |
| `dfl/chaos/` | Userspace chaos engine: TCP proxy (delay, bandwidth, loss, partitions), scenario YAML (time, round and phase triggers; `byzantine` switches), control CLI |
| `dfl/net/` | Logical-to-physical address routing (`DFL_ROUTES`), so every link can go through a proxy |
| `dfl/obs/` | Event emitter, collector, live checkers, metrics, dashboard |
| `dfl/deploy/` | Local launcher, per-node agent, plan (roles and ports), SLURM driver, LAN helper, result collection and merge, E0 / E5 / E11 drivers |
| `dfl/gossip/` | E13 / E14: topologies, D-PSGD / CHOCO gossip, SWIM state machine and simulator, gossip peer |
| `dfl/fedlora/` | E10: federated LoRA fine-tuning of Qwen2.5 (naive, FFA, FLoRA, full), text domains, the deployed run's emulated twin |
| `dfl/privacy/` | RDP accountant, membership inference (threshold and shadow models), gradient inversion |
| `dfl/exp.py`, `dfl/grid.py` | Experiment runner by ID (`experiments/registry.yaml`) and the resumable, shardable grid runner |
| `dfl/unlearning.py` | E12: exact rollback vs FedEraser vs retrain |
| `experiments/` | YAML configs per experiment (E0 to E14), `chaos/` scenarios, `demo/` configs, `registry.yaml` |
| `analysis/` | Plot scripts, one per figure |
| `figures/` | Committed result figures and summary tables |
| `scripts/slurm/` | sbatch scripts: deploy, grid arrays, Raft simulator, SecAgg benchmark, FedLoRA |
| `scripts/demo/` | The live demo driver, its per-act wrappers and the runbook |
| `deploy/docker/` | Optional Docker extra (Linux with root): image and compose file for the node agents |
