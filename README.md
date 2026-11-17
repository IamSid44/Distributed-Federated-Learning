# Distributed Federated Learning

Topic 26 course project: federated learning with a Raft-replicated coordinator,
secure aggregation and Byzantine robustness, built from scratch (no FL framework).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\python scripts\gen_proto.py
```

## Run

```powershell
# one federated run in emulation (config + dotted overrides)
python -m dfl.emulation.run --config experiments/e1/iid.yaml seed=1 rounds=20

# centralized baseline with matched epochs
python -m dfl.baselines.centralized --config experiments/e1/centralized.yaml

# any experiment by ID, through experiments/registry.yaml (every E0-E13 and its variants)
python -m dfl.exp --list                              # experiments, variants, run counts
python -m dfl.exp E8 --variant cifar --dry-run        # list the runs without starting anything
python -m dfl.exp E1 --seeds 0 1 2                    # mnist variant: configs, baseline, then the plot
python -m dfl.exp E8 --variant cifar --backend slurm  # print the sbatch array commands (cluster)

# a grid file directly: resumable, shardable, listable
python -m dfl.grid experiments/e2/grid.yaml --list
python -m dfl.grid experiments/e2/grid.yaml --shard 0/4

# deployment on one machine: 2 blob nodes, 3 Raft coordinator replicas, N clients
python -m dfl.deploy.local --config experiments/e1/iid.yaml --replicas 3 rounds=10

# ... with secure aggregation, a client that dies mid-protocol, and leader kills
python -m dfl.deploy.local --config experiments/e1/iid.yaml --replicas 3 secagg.enabled=true     "sim.sa_drop_after_share={2: 1}"     "chaos.failpoints=[{round: 2, point: keys}, {round: 4, point: unmasking}]"

# ... under a chaos scenario (delays, partitions, kills; every fault is logged), then the checkers
python -m dfl.deploy.local --config experiments/e5/base.yaml --replicas 3     --scenario experiments/chaos/leader_kill.yaml rounds=10 clients.n=8
python -m dfl.checkers.post runs/<run_id>

# live dashboard (cluster grid, phase timeline with chaos overlay, accuracy, checker board);
# runs started with DFL_OBS_ADDR=127.0.0.1:7900 or obs.push=127.0.0.1:7900 stream into it
python -m dfl.obs.dashboard --listen 127.0.0.1:8080 --ingest 127.0.0.1:7900

# Raft torture harness (randomized partitions, drops, crashes) and the SecAgg cost benchmark
python -m dfl.raft.sim --seeds 10000 --workers 8
python -m dfl.secagg.bench

pytest
```

Multi-node runs on a SLURM cluster (no root: the chaos proxy is a userspace TCP proxy) go through
`scripts/slurm/deploy.sbatch`; grids use `array_grid.sbatch`, FedLoRA `e10_gpu.sbatch`, the Raft
simulator `raft_sim.sbatch` and the SecAgg benchmark `bench.sbatch`. `python -m dfl.exp <ID>
--backend slurm` prints the exact commands.

Failpoints make the Raft leader exit at an exact point of an exact round:
`before_open`, `after_open`, `keys`, `collecting`, `after_deadline`, `unmasking`,
`after_aggregated`, `after_committed`. The launcher restarts the dead replica from
its on-disk state.

Every run writes `runs/<run_id>/` with the resolved config, git SHA, split
manifest and hash, per-round metrics (`metrics.jsonl`, `metrics.parquet`) and
the final model hash. Plots are produced only by `analysis/*.py`.

## Configuration rules worth knowing

`dfl.config.validate` rejects combinations that cannot work, so a bad grid fails before it runs:
compression with SecAgg; FedBuff (`async.enabled`) with robust aggregators, SecAgg or grouping; and a
robust aggregator (median, trimmed mean, Krum, norm clipping, FLTrust: `needs_individual_updates`)
under SecAgg unless `secagg.group_size` splits the cohort into at least two groups (the rule then runs
across group sums, as in E6). Krum logs `krum_guarantee=false` when fewer than `2f + 3` inputs arrive.
Deployment clients train on the CPU by default (`deploy.client_device: cpu`); emulation uses `device`.
FLTrust's clean root set is carved out of the test set, so it never overlaps a client shard.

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
| `dfl/client/` | Client process: training, fencing, failover, SecAgg client |
| `dfl/blobstore/` | Content-addressed, replicated blob nodes |
| `dfl/crypto/`, `dfl/secagg/` | Shamir sharing and primitive wrappers; the Bonawitz protocol, SecAgg+ (`graph.py`, Harary neighbourhoods) and the benchmark |
| `dfl/chaos/` | Userspace chaos engine: TCP proxy (delay, bandwidth, loss, partitions), scenario YAML, control CLI |
| `dfl/net/` | Logical-to-physical address routing (`DFL_ROUTES`), so every link can go through a proxy |
| `dfl/obs/` | Event emitter, collector, live checkers C1-C9, metrics, dashboard |
| `dfl/deploy/` | Local launcher, per-node agent, plan (roles and ports), SLURM driver, result collection and merge, E0 / E5 drivers |
| `dfl/gossip/` | E13: topologies, D-PSGD / CHOCO gossip, SWIM state machine and simulator, gossip peer |
| `dfl/fedlora/` | E10: federated LoRA fine-tuning of Qwen2.5 (naive, FFA, FLoRA, full) |
| `dfl/privacy/` | RDP accountant, membership inference, gradient inversion |
| `dfl/exp.py`, `dfl/grid.py` | Experiment runner by ID (`experiments/registry.yaml`) and the resumable, shardable grid runner |
| `dfl/unlearning.py` | E12: exact rollback vs FedEraser vs retrain |
| `experiments/` | YAML configs per experiment (E0 to E13), `chaos/` scenarios, `registry.yaml` |
| `analysis/` | Plot scripts, one per figure |
| `scripts/slurm/` | sbatch scripts: deploy, grid arrays, Raft simulator, SecAgg benchmark, FedLoRA |
