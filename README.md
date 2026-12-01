# Distributed Federated Learning

Distributed Systems course project (Topic 26) by Siddarth Gottumukkula and Shlok Sand.

Federated learning with a Raft-replicated coordinator, secure aggregation that survives
coordinator failover, differential privacy and Byzantine-robust aggregation, built from scratch
(no FL framework; libraries supply primitives only: PyTorch, gRPC, `cryptography`, Opacus,
Hugging Face). Around this core: asynchronous FedBuff, federated LoRA fine-tuning of a language
model, unlearning, update compression, and gossip learning with SWIM membership.

The thesis: federated learning hides four distributed-systems problems (the server is a single
point of failure, the server is a privacy risk, clients can lie, clients are slow and flaky). Each
is a guarantee we state precisely, implement with a classic mechanism (consensus, fencing,
idempotency, threshold cryptography, robust aggregation, deadlines), check automatically on every
run (invariants C1 to C10), and break on purpose (failpoints and a userspace chaos engine).

## Where to read

| | |
|---|---|
| [report/main.pdf](report/main.pdf) | Final report (LaTeX sources in `report/main.tex`, `report/sections/`) |
| [presentation/DFL_presentation.pptx](presentation/DFL_presentation.pptx) | The 10-minute talk, with speaker notes (regenerate with `python scripts/build_slides.py`) |
| [DEMO_GUIDE.md](DEMO_GUIDE.md) | Live-evaluation runbook: single laptop (offline), two laptops on a LAN, the SLURM cluster, the GPU server; talking points, troubleshooting |
| [report/REPORT.md](report/REPORT.md) | The full results write-up: every experiment, number and caveat, with the status table |
| [docs/README.md](docs/README.md) | Documentation, from first principles to the code: Raft and the round protocol, privacy and robustness, extensions, operations, every experiment |
| [figures/README.md](figures/README.md) | Index of every result figure and summary table, and the script that makes it |
| [figures/diagrams/README.md](figures/diagrams/README.md) | System and protocol diagrams (architecture, round lifecycle, pipelines, SecAgg and failover sequences, gossip, SWIM, deployment) |
| [scripts/demo/README.md](scripts/demo/README.md) | Per-act reference for the six-act live demo |
| [DFL_Writeup.pdf](DFL_Writeup.pdf) | The original proposal (Appendix C of the report compares it with what was delivered) |

## Headline results

All measured on the final code, 3 seeds unless stated; deployed runs on 1 to 5 SLURM CPU nodes.

| | Result |
|---|---|
| Emulation = deployment (E0) | In-process emulation and a 10-process gRPC deployment give bit-identical models (3 of 3 seeds); the same holds for deployed FedLoRA adapters |
| Leader failover (E5) | Leader killed in each of 8 phases, plain and SecAgg: 80 of 80 runs pass every checker; new leader in 1.1–1.7 s, next commit 1.7–6.2 s later |
| Raft | Our own Raft passes 10,000 randomized fault schedules (3 replicas) and 2,000 (5 replicas) ([log](figures/raft_sim_summary.log)); 5 planted bugs are each caught |
| Integration run | 200 SecAgg+ rounds on CIFAR-10 under repeated leader kills, partitions, pauses and client crashes: all checkers green (24 leader terms, 3,995 updates counted once, 200 aggregates recomputed bit for bit) |
| Secure aggregation (E7) | SecAgg+ per-client cost grows logarithmically (log-log slope 0.2 vs 1.0 for classic); its price is aborts above about 10% dropout |
| Privacy vs robustness (E6) | Robust aggregation over SecAgg groups of size g faces 1 − (1 − f)^g poisoned groups, matched within 2 points by measurement |
| Byzantine robustness (E8) | On CIFAR-10 only Krum and Multi-Krum stop a backdoor (ASR 4–6% vs 98% undefended), at a clean-accuracy cost; MNIST results do not transfer |
| Async FedBuff (E11) | Deployed: 97% accuracy in 14 s vs 36 s for synchronous FedAvg with stragglers |
| Federated LoRA (E10) | Qwen2.5-1.5B on Dolly-15k: all rules 4–5% below the base model's perplexity and within 0.05 of each other; LoRA uploads 1/84 of full fine-tuning's bytes |
| Unlearning (E12) | Exact rollback reproduces full retraining bit for bit in 21 of 21 runs at 0.67 of the cost |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python -m pip install -e ".[dev,llm,dash]"
.\.venv\Scripts\python scripts\gen_proto.py
```

`llm` is only needed for E10 (FedLoRA), `dash` for the live dashboard, `track` (`wandb`, `huggingface_hub`) for the
optional result mirrors below. On Linux use `.venv/bin/python` and the CPU or CUDA torch wheel of the machine.

### Results off git: Weights & Biases and Hugging Face (optional)

Put `WANDB_API_KEY`, `WANDB_ENTITY`, `HF_TOKEN` and `HF_USER` in a `.env` file at the repo root (gitignored, never
committed). Then:

```powershell
$env:DFL_WANDB = "1"                                  # emulation runs mirror every metrics row to W&B live
python -m dfl.obs.wandb_sink runs/<run_id> ...        # upload finished runs (deployed runs, archives): one W&B run each
python scripts/publish_results.py wandb --project dfl-final   # summary tables + figures as one W&B run and artifact
python scripts/publish_results.py hf --repo <user>/dfl-results # figures, run archives, report, slides -> private HF dataset
```

`runs/<run_id>/metrics.jsonl` stays the source of truth; the mirrors never change or break a run. The project's own
copies: W&B project `iamsid44-iiit-hyderabad/dfl-final` (every archived and rerun run) and the private HF dataset
`siddarthg44/dfl-results` (figures, the three run archives in `runs/_archive/`, the report).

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
| `analysis/` | Analysis scripts, one per experiment (`systems.py`: the integration run's systems view) |
| `figures/` | Committed result figures and summary tables ([index](figures/README.md)) |
| `report/` | Final report (`main.pdf`, LaTeX sources) and the Markdown results write-up `REPORT.md` |
| `docs/` | Documentation chapters and glossary ([start here](docs/README.md)) |
| `tests/` | Unit and property tests (`pytest`) |
| `scripts/slurm/` | sbatch scripts: deploy, grid arrays, Raft simulator, SecAgg benchmark, FedLoRA |
| `scripts/server/` | How the experiment batches were run: GPU-server tmux lanes and work queue, cluster batch submission |
| `scripts/demo/` | The live demo driver, its per-act wrappers and the runbook |
| `deploy/docker/` | Optional Docker extra (Linux with root): image and compose file for the node agents |
