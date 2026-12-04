# Distributed Federated Learning

Federated learning with a Raft-replicated coordinator, secure aggregation that survives coordinator failover,
differential privacy and Byzantine-robust aggregation, built from scratch. No FL framework: PyTorch, gRPC,
`cryptography`, Opacus and Hugging Face supply primitives only.

Federated averaging itself is simple. The system around it has four distributed-systems problems, and each one gets a
classic mechanism, an automatic check after every run, and a chaos engine that tries to break it:

| Problem | Mechanism | Checked by |
|---|---|---|
| The coordinator is a single point of failure | 3 replicas with our own Raft; the round lifecycle is a replicated state machine; every message fenced by `(term, round)` | C1, C2, C4, C5 |
| Updates leak private data | Secure aggregation (Bonawitz, and SecAgg+ with logarithmic cost), survivor set committed through Raft before unmasking; distributed DP | C7, C8, C9 |
| Clients can lie | Median, trimmed mean, Krum, Multi-Krum, norm clipping, FLTrust, applied across SecAgg group sums | backdoor success rate |
| Clients are slow, flaky and non-IID | Deadlines, minimum participation `K`, FedProx, asynchronous FedBuff | C6 |

C3 (every model recomputed bit for bit from the logged inputs) and C10 (same config and seed, same model) cover
determinism. Around the core: federated LoRA fine-tuning of an LLM, unlearning, update compression, and gossip learning
with SWIM membership.

![Architecture](figures/diagrams/arch_macro.png)

The Raft log carries only round metadata and hashes (about 3.1 kB per round); model and update tensors go through a
content-addressed blob store (about 30 MB per round). The same plugins run in two modes: **emulation** (one process,
many virtual clients, for sweeps) and **deployment** (separate processes over gRPC, a userspace fault-injection proxy on
every link). The two give bit-identical models.

## Results

Three seeds unless stated; deployed runs on 1 to 5 SLURM CPU nodes. Details and caveats in
[docs/06](docs/06-experiments-and-results.md); slides in [docs/slides.pdf](docs/slides.pdf).

| | Result |
|---|---|
| Emulation = deployment (E0) | Bit-identical final models for 3 of 3 seeds; also for deployed LoRA adapters |
| Leader failover (E5) | Leader killed in each of 8 phases, plain and SecAgg: 80 of 80 runs pass every checker; new leader in 1.1–1.7 s, next commit 1.7–6.2 s after the crash |
| Raft | 10,000 random fault schedules (3 replicas) and 2,000 (5 replicas) with no violation; 5 of 5 planted bugs caught |
| Integration run | 200 SecAgg+ rounds on CIFAR-10 under leader kills, partitions, pauses and client crashes: every checker green (24 terms, 3,995 updates counted once) |
| Secure aggregation (E7) | SecAgg+ per-client cost grows as log n (slope 0.20 vs 1.04 for classic); it aborts rounds above about 10% dropout |
| Privacy vs robustness (E6) | Robust rules over SecAgg groups of size g face `1 − (1 − f)^g` poisoned groups; measured within 2 points |
| Byzantine clients (E8) | On CIFAR-10 with 20% backdoor attackers only Krum and Multi-Krum hold (ASR 6% and 4% vs 98% for FedAvg), at a clean-accuracy cost; MNIST results do not transfer |
| Non-IID data (E1) | CIFAR-10: centralized 78.6%, FedAvg IID 76.6%, Dirichlet 0.1 68.9%, two classes per client 65.1% |
| Async FedBuff (E11) | Deployed with stragglers: 97% accuracy in 14 s vs 36 s for synchronous FedAvg |
| Federated LoRA (E10) | Qwen2.5-1.5B on Dolly-15k: every aggregation rule within 0.05 perplexity of the others; FFA-LoRA uploads 150× fewer bytes than full fine-tuning |
| Unlearning (E12) | Exact rollback equals retraining bit for bit in 21 of 21 runs at 0.67 of the cost |

Limitations: Raft has no pre-vote, snapshots or membership changes; secure aggregation is semi-honest (it covers a
crashing leader, not a lying one); C10 holds only for runs with identical round membership.

## Quick start

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision                         # pick the CPU or CUDA wheel for your machine
pip install -e ".[dev,dash]"                          # extras: llm (FedLoRA), track (W&B / Hugging Face)
python scripts/gen_proto.py                           # generate the gRPC stubs
pytest
```

A federated run in emulation, then the same system deployed as processes (2 blob nodes, 3 Raft replicas, clients) with
the leader killed during the run, then the checkers:

```bash
python -m dfl.emulation.run --config experiments/e1/iid.yaml seed=1 rounds=20
python -m dfl.deploy.local --config experiments/e5/base.yaml --replicas 3 \
    --scenario experiments/chaos/leader_kill.yaml rounds=10 clients.n=8
python -m dfl.checkers.post runs/<run_id>
```

Configs are YAML with dotted overrides (`secagg.enabled=true`, `aggregation.aggregator=median`). Every run writes
`runs/<run_id>/` with the resolved config, git SHA, per-round metrics and the final model hash. More:

```bash
# secure aggregation, a client that dies mid-protocol, two leader kills at exact phases
python -m dfl.deploy.local --config experiments/e1/iid.yaml --replicas 3 secagg.enabled=true \
    "sim.sa_drop_after_share={2: 1}" "chaos.failpoints=[{round: 2, point: keys}, {round: 4, point: unmasking}]"

# mixed chaos (delay, loss, partitions, kills) with roles on 3 loopback hosts
python -m dfl.deploy.local --config experiments/e5/base.yaml --replicas 3 --hosts 3 \
    --scenario experiments/chaos/mixed.yaml rounds=8

# live dashboard; runs started with DFL_OBS_ADDR=127.0.0.1:7900 stream into it
python -m dfl.obs.dashboard --listen 127.0.0.1:8080 --ingest 127.0.0.1:7900
python -m dfl.obs.dashboard --replay runs/<run_id> --speed 5

# a guided demo in five acts: equivalence, leader kills, SecAgg under failure, Byzantine clients, mixed chaos
python scripts/demo/demo.py prepare && python scripts/demo/demo.py act2
```

See [scripts/demo/README.md](scripts/demo/README.md) for the demo, and `make help` for the same commands as Make targets.

## Reproducing the experiments

Every experiment runs by ID through [experiments/registry.yaml](experiments/registry.yaml): it runs the configs and
seeds, then the analysis script that writes the figure and summary table to [figures/](figures/README.md).

```bash
python scripts/prep_data.py                    # download CIFAR-10 and FEMNIST once (MNIST downloads on first use)
python -m dfl.exp --list                       # experiments, variants and run counts
python -m dfl.exp E1 --seeds 0 1 2             # MNIST variant: grid, centralized baseline, plot
python -m dfl.exp E8 --variant cifar --dry-run # list the runs without starting them
python -m dfl.exp E8 --variant cifar --backend slurm   # print sbatch array commands instead
python -m dfl.raft.sim --seeds 10000 --workers 8       # randomized Raft fault schedules
python -m dfl.secagg.bench                     # SecAgg cost benchmark (E7)
```

| ID | Question | ID | Question |
|---|---|---|---|
| E0 | emulation vs deployment | E8 | attacks × defenses × attacker fraction |
| E1 | FedAvg vs centralized under non-IID splits | E9 | DP cost, membership inference, gradient inversion |
| E2 | sample weighting, FedProx | E10 | federated LoRA (needs the `llm` extra and a GPU) |
| E3 | local epochs vs rounds and bytes | E11 | async FedBuff vs sync |
| E4 | stragglers, deadlines, `K` | E12 | unlearning |
| E5 | leader failover, chaos, the 200-round run | E13 | update compression |
| E6 | SecAgg group size vs backdoor | E14 | gossip learning, SWIM |
| E7 | SecAgg cost | RAFT | Raft simulator |

Grids are resumable and can be shared: `python -m dfl.grid <grid.yaml> --claim` in several terminals or machines splits
the runs between them. The emulation sweeps used a 2-GPU machine; MNIST runs fit on a laptop.

The raw runs behind every figure (configs, metrics, checker reports) are in the Hugging Face dataset
[`siddarthg44/dfl-results`](https://huggingface.co/datasets/siddarthg44/dfl-results) and the W&B project
[`iamsid44-iiit-hyderabad/dfl-final`](https://wandb.ai/iamsid44-iiit-hyderabad/dfl-final). Extract the archives into
`runs/` and run `python analysis/<experiment>.py` to regenerate a figure without retraining.

## Several machines

- **SLURM** (no root needed): [scripts/slurm/deploy.sbatch](scripts/slurm/deploy.sbatch) runs one agent per node, drives
  the run, collects the results and runs the checkers. Other sbatch scripts cover grid arrays, the Raft simulator,
  the SecAgg benchmark and FedLoRA.
- **A few LAN machines**: `python -m dfl.deploy.lan plan --config experiments/e1/iid.yaml --hosts IP_A IP_B IP_C`
  writes the plan and prints the command to run on each machine.
- **Docker** (Linux, optional): [deploy/docker/](deploy/docker/) runs the same agents in containers (`make docker-up HOST=<ip>`).

[docs/05](docs/05-codebase-and-operations.md) covers launching, fault injection and running at scale.

## Configuration rules

`dfl.config.validate` rejects combinations that cannot work, so a bad grid fails before it starts: compression with
SecAgg; FedBuff with robust aggregators, SecAgg or grouping; and a robust aggregator under SecAgg unless
`secagg.group_size` splits the cohort into at least two groups (the rule then runs across group sums). Krum logs
`krum_guarantee=false` when fewer than `2f + 3` inputs arrive. FLTrust's clean root set is carved from the test set.
`init.model_path` starts a run from a saved model instead of the seeded init.

## Layout

| Path | What |
|---|---|
| `dfl/raft/` | Raft core (pure, no I/O), randomized simulator, durable storage, gRPC node |
| `dfl/coordinator/` | Round state machine (the replicated state), gRPC coordinator, SecAgg leader logic |
| `dfl/client/` | Client process: training, fencing, failover, SecAgg client, Byzantine behaviour |
| `dfl/blobstore/` | Content-addressed, replicated blob nodes |
| `dfl/secagg/`, `dfl/crypto/` | Bonawitz secure aggregation, SecAgg+, Shamir sharing, benchmark |
| `dfl/plugins/` | Trainers, aggregators, selectors, DP transforms, attacks, compression |
| `dfl/emulation/`, `dfl/baselines/` | In-process federation, batched trainer, FedBuff; centralized baseline |
| `dfl/checkers/` | Post-run invariant checkers C1 to C10 |
| `dfl/chaos/`, `dfl/net/` | Userspace fault-injection proxy, scenarios, failpoints; address routing through the proxies |
| `dfl/deploy/` | Local launcher, node agents, SLURM and LAN drivers, result collection |
| `dfl/obs/` | Event stream, live checkers, metrics, dashboard |
| `dfl/privacy/`, `dfl/fedlora/`, `dfl/gossip/`, `dfl/unlearning.py` | DP accounting and privacy attacks; federated LoRA; gossip and SWIM; unlearning |
| `dfl/exp.py`, `dfl/grid.py` | Experiment runner by ID; resumable, shardable grid runner |
| `experiments/`, `analysis/`, `figures/` | Configs and chaos scenarios; one analysis script per experiment; the resulting figures |
| `tests/` | Unit and property tests |
| `docs/` | Documentation and slides |

## Documentation

[docs/](docs/README.md) explains the system from first principles, for readers who know Python but not Raft, secure
aggregation or differential privacy: foundations, Raft and the round state machine, privacy and robustness, the
extensions, the codebase, and every experiment with its setup and results. [docs/slides.pdf](docs/slides.pdf) is a
30-slide overview.

## Authors

Siddarth Gottumukkula and Shlok Sand.
