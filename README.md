# Distributed Federated Learning

Topic 26 course project: federated learning with a Raft-replicated coordinator,
secure aggregation, differential privacy and Byzantine robustness, built from scratch
(no FL framework), plus federated LoRA fine-tuning of a small language model.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python -m pip install -e ".[dev,privacy,fedlora]"
.\.venv\Scripts\python scripts\gen_proto.py
```

## Run

```powershell
# one federated run in emulation (config + dotted overrides)
python -m dfl.emulation.run --config experiments/e1/iid.yaml seed=1 rounds=20

# centralized baseline with matched epochs
python -m dfl.baselines.centralized --config experiments/e1/centralized.yaml

# a whole experiment over seeds, then its plot
python -m dfl.exp E1 --seeds 0 1 2

# deployment on one machine: 2 blob nodes, 3 Raft coordinator replicas, N clients
python -m dfl.deploy.local --config experiments/e1/iid.yaml --replicas 3 rounds=10

# ... with secure aggregation, a client that dies mid-protocol, and leader kills
python -m dfl.deploy.local --config experiments/e1/iid.yaml --replicas 3 secagg.enabled=true \
    "sim.sa_drop_after_share={2: 1}" \
    "chaos.failpoints=[{round: 2, point: keys}, {round: 4, point: unmasking}]"

# a grid of runs from one YAML file (resumable: finished runs are skipped)
python -m dfl.grid experiments/e9/grid.yaml

# privacy (E9): gradient inversion of FedSGD updates; unlearning (E12)
python -m dfl.privacy.inversion
python -m dfl.unlearning --seeds 0 1 2

# federated LoRA on Qwen2.5-0.5B (E10): emulation, and 20 rounds through Raft and the blob store
python -m dfl.fedlora.run --config experiments/e10/base.yaml fedlora.method=ffa
python -m dfl.deploy.local --config experiments/e10/deploy.yaml --replicas 3

# post-run safety checkers C1 to C10 on deployed runs
python -m dfl.checkers.post runs/<run_dir> ...

# Raft torture harness (randomized partitions, drops, crashes) and the SecAgg cost benchmark
python -m dfl.raft.sim --seeds 10000 --workers 8
python -m dfl.secagg.bench

pytest
```

Failpoints make the Raft leader exit at an exact point of an exact round:
`before_open`, `after_open`, `keys`, `collecting`, `after_deadline`, `unmasking`,
`after_aggregated`, `after_committed`. The launcher restarts the dead replica from
its on-disk state.

Every run writes `runs/<run_id>/` with the resolved config, git SHA, split
manifest and hash, per-round metrics (`metrics.jsonl`, `metrics.parquet`) and
the final model hash. Plots are produced only by `analysis/*.py`.

## Layout

| Path | What |
|---|---|
| `dfl/interfaces/` | The six plugin ABCs and shared types (frozen at `v0.1-interfaces`) |
| `dfl/proto/` | `fl.proto` (client, coordinator, blob store, round log), `raft.proto` |
| `dfl/core/` | Round policy: deadline, extension, minimum participation K |
| `dfl/data/` | Datasets and splits (IID, Dirichlet, pathological, quantity) |
| `dfl/plugins/` | Trainers, aggregators (FedAvg, median, trimmed mean, Krum, norm clip, FLTrust), attacks, selectors, DP transforms (clip, noise, quantize) |
| `dfl/emulation/` | In-process reference federation (sync) and async FedBuff |
| `dfl/privacy/` | RDP accounting (Opacus), membership inference, gradient inversion |
| `dfl/fedlora/` | LoRA layer, naive / FFA-LoRA / FLoRA / full fine-tune, text domains |
| `dfl/unlearning.py` | Exact rollback vs FedEraser vs retraining |
| `dfl/checkers/` | Post-run safety checkers C1 to C10 |
| `dfl/baselines/` | Centralized baseline |
| `dfl/coordinator/` | Round state machine (the replicated state), log interface, gRPC coordinator, SecAgg leader logic |
| `dfl/raft/` | Raft core (pure), torture harness, durable storage, gRPC node |
| `dfl/client/` | Client process: training, fencing, failover, SecAgg client |
| `dfl/blobstore/` | Content-addressed, replicated blob nodes |
| `dfl/crypto/`, `dfl/secagg/` | Shamir sharing and primitive wrappers; the Bonawitz protocol and its benchmark |
| `dfl/deploy/` | Local launcher for the multi-process deployment, E0 and E5 drivers |
| `dfl/workloads.py` | What deployed clients train (vision or FedLoRA) |
| `experiments/` | YAML configs and grids per experiment (E0 to E12) |
| `figures/` | Committed result figures and summary tables |
| `analysis/` | Plot scripts, one per figure |
