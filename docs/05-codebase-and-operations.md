# 05. Codebase and operations

How the repository is organized, how one round flows through the code, how a deployed run is launched, faulted and checked, and how to run grids and deployments at scale. Read chapters 01 to 03 first.

## 5.1 Package map

| Path | What it does |
|---|---|
| [dfl/interfaces/](../dfl/interfaces/) | the six plugin interfaces and shared value types (`Shard`, `WeightedInput`, `RoundContext`) |
| [dfl/config.py](../dfl/config.py) | defaults, YAML with `base:` inheritance, dotted overrides, validation, config hash |
| [dfl/data/](../dfl/data/) | MNIST, CIFAR-10, FEMNIST; splits; per-client shard files |
| [dfl/plugins/](../dfl/plugins/) | trainers and model zoo, aggregators (FedAvg, robust), attacks, DP transforms, compression, selectors, modes |
| [dfl/core/round_policy.py](../dfl/core/round_policy.py) | deadline, single extension, `K`, cohort size |
| [dfl/emulation/](../dfl/emulation/) | in-process federation ([sync.py](../dfl/emulation/sync.py)), batched vmap trainer, FedBuff, CLI |
| [dfl/coordinator/](../dfl/coordinator/) | round state machine, replicated-log interface, gRPC coordinator, SecAgg leader logic |
| [dfl/raft/](../dfl/raft/) | pure Raft core, durable storage, gRPC node, simulator |
| [dfl/client/node.py](../dfl/client/node.py) | a deployed client: join, train, upload, fencing, failover, SecAgg client side, Byzantine mode |
| [dfl/blobstore/](../dfl/blobstore/) | content-addressed store, replicated gRPC service with anti-entropy |
| [dfl/crypto/](../dfl/crypto/), [dfl/secagg/](../dfl/secagg/) | Shamir, primitives, the Bonawitz protocol, SecAgg+ graphs, the E7 benchmark |
| [dfl/privacy/](../dfl/privacy/) | RDP accountant, loss-threshold and shadow-model MIA, gradient inversion |
| [dfl/fedlora/](../dfl/fedlora/), [dfl/workloads.py](../dfl/workloads.py) | E10: Dolly sweep (PEFT) and flat deployable adapters; what a deployed client trains |
| [dfl/gossip/](../dfl/gossip/), [dfl/unlearning.py](../dfl/unlearning.py) | E14 gossip and SWIM; E12 unlearning |
| [dfl/common/](../dfl/common/) | hashing, fixed point, seeds, flat vectors, serialization, `gpulock`, `cpus` (thread sizing) |
| [dfl/checkers/post.py](../dfl/checkers/post.py) | post-run checkers C1 to C10 |
| [dfl/chaos/](../dfl/chaos/), [dfl/net/routes.py](../dfl/net/routes.py) | userspace fault-injection proxy, rules, scenarios, engine; logical-to-proxy address routing |
| [dfl/obs/](../dfl/obs/) | event emitter, collector, live checkers, Prometheus metrics, dashboard |
| [dfl/deploy/](../dfl/deploy/) | plan builder, per-node agent, local launcher, SLURM prepare/drive, LAN helper, collect/merge, E0/E5/E11 drivers |
| [dfl/exp.py](../dfl/exp.py), [dfl/grid.py](../dfl/grid.py) | run any experiment by ID through [experiments/registry.yaml](../experiments/registry.yaml); resumable, shardable, claimable grids |
| [experiments/](../experiments/), [analysis/](../analysis/) | YAML configs and chaos scenarios; one plot script per experiment (reads `runs/`, writes `figures/`) |
| [scripts/slurm/](../scripts/slurm/), [scripts/demo/](../scripts/demo/) | sbatch scripts for grids and deployments (section 5.9); the live demo |

## 5.2 Plugins, modes, emulation and deployment

The six plugin interfaces ([plugins.py](../dfl/interfaces/plugins.py)) are `Trainer` (`init_model`, `train` returning `(delta, n_k, loss)`, `evaluate`), `Transform` (a client pipeline stage: clip, noise, quantize; masking is done by the SecAgg client code), `Aggregator`, `Attack`, `Selector` and `Mode`. Both execution modes drive the same plugin objects, which is what lets E0 compare them. `EmulationMode` and `DeploymentMode` ([modes.py](../dfl/plugins/modes.py)) mainly declare what each mode supports, which `config.validate` enforces.

| | Emulation | Deployment |
|---|---|---|
| Processes | one; virtual clients in a loop | 3 coordinator replicas, 2 blob nodes, N clients as OS processes |
| Transport, clock | none; **simulated** clock (`sim_clock_s`) | gRPC; real wall clock |
| Faults | `sim.*` config: slowdown, crash, dropout | failpoints, process kills and pauses, and network faults through the chaos proxy |
| Speed-up | `emulation.batched=true`: one `torch.func.vmap` step for a whole cohort (allclose, not bit-identical, to the sequential trainer) | clients on CPU by default, each sized to its share of the CPUs |
| Used for | the big sweeps (E1 to E4, E6, E8, E9, E11, E12, E13, E14) | systems claims (E0, E5, the 200-round run, the determinism check, deployed E10 and E11, the demo) |
| Entry | `python -m dfl.emulation.run --config ...` | `python -m dfl.deploy.local --config ...` |

## 5.3 Configs, grids and the registry

A config YAML may start with `base: ../spec_base.yaml`; it is merged over the defaults, then dotted command-line overrides (`a.b=value`) apply, then validation, then the resolved config is hashed. All processes of a deployment must hash the same config; a client refuses to train otherwise.

A **grid** ([grid.py](../dfl/grid.py)) lists `fixed` overrides, `axes` (every combination), `extra` single runs and `seeds`. A run whose name and seed already finished is skipped, so an interrupted grid resumes. Options:

- `--list` shows every run with its index and `done`/`todo`; `--shard i/n` keeps runs `i, i+n, i+2n, ...` (a SLURM array task per shard).
- `--claim` lets **several processes share one grid**: before starting a run, a worker creates `runs/_claims/<name>_s<seed>.json` exclusively (host, pid, time); another worker that finds the file skips the run. A claim is stale, and taken over, if its pid is dead on the same host or it is older than 12 h.
- Grid key `isolate: true` runs every entry in a fresh subprocess, so its GPU memory is freed afterwards.

**Run by experiment ID.** `python -m dfl.exp <ID> [--variant V]` looks the experiment up in [registry.yaml](../experiments/registry.yaml), runs its steps (grid, centralized, deploy, deploy_chaos, secagg_bench, fedlora, inversion, shadow, swim_sim, raft_sim, ...) and then the analysis scripts. `--dry-run` lists the runs; `--backend slurm` prints `sbatch` lines instead; `--no-plot` skips analysis; `python -m dfl.exp --list` shows everything.

Every run writes `runs/<run_id>/` with `run_id = <timestamp>_<name>_<config hash>`: the resolved `config.yaml`, `meta.json` (git SHA, final accuracy, `final_model_sha256`, ε and MIA where relevant), `metrics.jsonl` (one row per round attempt), `split.json`. Deployed runs add `coordinator_events.jsonl`, `submissions.jsonl`, `obs/*.jsonl`, `chaos.jsonl`, `checks.json` and, for multi-node runs, `plan.json` and `procs/<host>/`.

## 5.4 One round through the code (deployment, plain FedAvg)

```mermaid
sequenceDiagram
    participant Cl as Client c003
    participant Co as Leader r0
    participant Rf as Raft (r0, r1, r2)
    participant Bl as Blob nodes
    Co->>Rf: propose OpenRound(7, base hash, cohort, deadline)
    Rf-->>Co: committed and applied
    Co-->>Cl: RoundStart(fence 4/7, model hash, deadline)
    Cl->>Bl: GetBlob(model hash), verified
    Cl->>Cl: train E epochs -> delta, n_k
    Cl->>Bl: PutBlob(delta) -> update hash
    Cl->>Co: SubmitUpdate(fence 4/7, update hash, n_k, weight)
    Co->>Rf: propose UpdateAccepted
    Co-->>Cl: ACCEPTED (DUPLICATE on a retry)
    Note over Co: _close_round: until T or all in; one extension if < K; snapshot
    Co->>Bl: GetBlob each accepted update (sorted by client id)
    Co->>Co: fixed-point weighted mean; new = model + server_lr * agg
    Co->>Rf: propose Aggregated, then Committed
    Co-->>Cl: RoundCommitted
```

Where it happens: clients find the leader by following `NOT_LEADER` hints, `Join`, then open the `Subscribe` stream ([client/node.py](../dfl/client/node.py)). The leader's `_one_round`, `_submit`, `_close_round` and `_aggregate_and_commit` are in [server.py](../dfl/coordinator/server.py); every transition goes through `_propose`, which returns only once the entry is committed and applied. With SecAgg, the key rounds, masked uploads, `SurvivorsCommitted` and unmasking slot in between ([secagg_leader.py](../dfl/coordinator/secagg_leader.py)). If `r0` dies after the accept, `r1` wins term 5, finds round 7 `collecting` in its log and resumes it; clients rejoin and resubmit under fence 5/7 (chapter [02](02-raft-and-rounds.md)).

## 5.5 Launching a deployed run: plan, agents, drive, collect, check

One file, `plan.json` ([plan.py](../dfl/deploy/plan.py), [plan_schema.py](../dfl/deploy/plan_schema.py)), describes a multi-node run: per node, the processes to start (role, argv, restart policy, environment) and the proxy links; plus a route table.

- **Roles** from hosts `h0..`: replicas `r0, r1, r2` on `h0..h2`, blob nodes on `h3`, `h4`, clients round-robin from `h3`; with fewer hosts the roles wrap around.
- **Ports**: a 100-port block per job, `20000 + (jobid mod 400) · 100`.
- **Routes**: every process dials the peer's *logical* address; [`dfl.net.routes.resolve`](../dfl/net/routes.py) maps it through the JSON file named by `DFL_ROUTES` to a local proxy port, and that proxy forwards to the real endpoint. So every cross-process connection, Raft included, passes a point where faults can be injected. Servers still bind their logical ports.
- **Agent** ([agent.py](../dfl/deploy/agent.py)), one per node: writes the routes file, starts the proxies and the node's processes, restarts crashed ones per policy (that is how a killed coordinator comes back from its disk), and serves a small JSON-over-TCP control API (`kill`, `pause`, `resume`, `restart`, `set_rule`, `clear_rule`, `status`, `shutdown`).
- **Drive** ([slurm.py](../dfl/deploy/slurm.py) `drive`, not actually SLURM-specific): plays the chaos scenario, waits for the coordinators to finish, heals, shuts the agents down.
- **Collect** ([collect.py](../dfl/deploy/collect.py)): `push` copies each node's node-local directory to `runs/<id>/procs/<host>/`; `merge` rebuilds the normal run layout (events de-duplicated, one metrics row per round, Raft logs, client state, blobs). Idempotent.
- **Check**: `python -m dfl.checkers.post runs/<id>` (`--skew-ms` tolerates clock skew between nodes).

The same plan runs in four ways: `python -m dfl.deploy.local` (one machine, loopback, optionally `--hosts 3` loopback "nodes"), `scripts/slurm/deploy.sbatch` (SLURM), `python -m dfl.deploy.lan` (a few lab machines started by hand) and an optional Docker image ([deploy/docker/](../deploy/docker/), Linux with root only).

**The post-run checkers** ([post.py](../dfl/checkers/post.py)) trust only the log prefix a majority of replicas agrees on:

| | Invariant | Evidence |
|---|---|---|
| C1 | at most one leader per term | coordinator events of all replicas |
| C2 | an update counts only in its round, at most once | replayed log + submission audit |
| C3 | applied delta = aggregate of the logged inputs, bit for bit | recompute from blobs |
| C4 | replicas that applied round r agree on its model hash | per-replica logs |
| C5 | no late or stale-term upload accepted | audit vs logged deadlines and terms |
| C6 | a round commits only with ≥ K inputs | replayed log |
| C7 | no client revealed both share types for one peer | client reveal logs |
| C8 | masked sum = plain sum | enforced by the SecAgg test oracle |
| C9 | unmasking only after the survivor sets committed | event times vs log indices |
| C10 | same config and seed give the same final model | across two runs (`post.py RUN_A RUN_B`) |

## 5.6 Fault injection without root: the chaos proxy and scenarios

The cluster gives no root, so `tc netem`, `iptables` and Docker are out. The fault injector sits **in the application's own path**: the per-link TCP proxy ([proxy.py](../dfl/chaos/proxy.py)). A link **rule** ([rules.py](../dfl/chaos/rules.py)) can set `delay_ms` and `jitter_ms` (chunks are held, never reordered), `rate_kbit` (a token bucket; backpressure reaches the sender), `loss` (a "lost" chunk stalls `200 ms · 2^k`, like TCP retransmission), `rst_prob` (connection resets) and `partition` (`blackhole`: accept but forward nothing, callers time out; `reject`: reset everything, callers see errors). Rules are layered per fault, so healing one never disturbs another. Limit: above TCP there are no packets to drop; the proxy imitates what the application sees.

Worked example: `delay_ms 80, rate_kbit 50000` into the leader. A 6.65 MB upload at 50 Mbit/s (6.25 MB/s) takes about 1.1 s plus the delay: slow but it arrives. Add `loss: 0.02` and about one chunk in 50 stalls 0.2 s, then 0.4 s, 0.8 s if losses repeat.

A **scenario** ([scenario.py](../dfl/chaos/scenario.py)) is a seeded YAML timeline in [experiments/chaos/](../experiments/chaos/):

```yaml
failpoints:
  - {round: 8, point: after_aggregated}     # an exact-point leader exit (chapter 02)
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

- **Actions**: `netem`, `partition`, `kill`, `pause`, `restart`, `heal`, `byzantine`.
- **Targets**: `leader`, `follower(s)`, `random_client`, `clients`, `node:<host>`, `proc:<name>`, `role:<role>`, `all`.
- **Triggers**: exactly one of `at` (seconds after the first leader), `at_round`, `at_phase` (once the leader logs that phase event; lands about 0.5 s later), `every`, `every_rounds`; `for:` heals after that many seconds.
- `failpoints` and the `byzantine` event are **compiled into the run config** before start, so they fire at exactly the same point every run; everything random draws from `(seed, purpose, event, firing)`.

The [engine](../dfl/chaos/engine.py) polls every coordinator directly (never through a proxy) to resolve "leader" at the moment a fault fires, then tells the agents what to do. A partition isolates the target's node (all links in and out). Every fault is logged to `chaos.jsonl`. Shipped scenarios: `leader_kill`, `partition_leader`, `slow_links`, `client_churn`, `mixed` (the 50-round determinism check), `mixed_200` (the 200-round integration run) and the `demo_*` set.

## 5.7 Watching a run: events, live checkers, dashboard

Every process calls [`emit.emit(stream, **fields)`](../dfl/obs/emit.py): one JSON line appended to `<run>/obs/<node>.jsonl` (the durable copy) and, if `DFL_OBS_ADDR` is set, pushed to a collector through a bounded queue that drops the oldest record rather than ever slowing Raft or training. The **collector** ([collector.py](../dfl/obs/collector.py)) runs **live checkers** ([live_checks.py](../dfl/obs/live_checks.py)): incremental versions of C1, C2, C4 to C7 and C9, plus four liveness monitors (longest leaderless interval, longest gap between commits, abort rate, recovery time after each fault). A live verdict can be `inconclusive` if events it needs were dropped, so trust the post-run table for the report. The **dashboard** (`python -m dfl.obs.dashboard`) shows the cluster grid, a phase timeline with the chaos faults drawn over it, accuracy and backdoor ASR, and the checker board. `--replay runs/<id>` replays a finished run; `python -m dfl.obs.collector --replay runs/<id> --compare-post` checks that live and post-run checkers agree. `deploy.sbatch` does not start a collector or dashboard; replay afterwards.

## 5.8 Running locally

```powershell
.\.venv\Scripts\python scripts\gen_proto.py                     # once, and after editing a .proto
.\.venv\Scripts\python -m pytest -q                             # tests
.\.venv\Scripts\python -m dfl.exp --list
.\.venv\Scripts\python -m dfl.deploy.local --config experiments/e1/iid.yaml --replicas 3 --scenario experiments/chaos/leader_kill.yaml rounds=4 clients.n=4
```

Laptops are for tests, tiny smoke runs, the dashboard and demo rehearsal; real sweeps want a GPU machine or a cluster (section 5.9).

## 5.9 Running at scale

Nothing needs root: the chaos proxy is a userspace TCP proxy and all state lives on local disk.

**Emulation grids.** Start `python -m dfl.grid <grid.yaml> --claim` in as many terminals or machines as you like (pin one GPU each with `CUDA_VISIBLE_DEVICES`). Each worker claims a run by creating `runs/_claims/<name>_s<seed>.json` exclusively, runs it and moves on; finished runs are skipped, so a crashed worker is simply restarted. Run `python scripts/prep_data.py` once first so workers never race on a dataset download. On SLURM, `python -m dfl.exp <ID> --backend slurm` prints the array-job commands ([array_grid.sbatch](../scripts/slurm/array_grid.sbatch)).

**Deployed runs on SLURM.** [deploy.sbatch](../scripts/slurm/deploy.sbatch) runs `prepare` → one agent per node with `srun --overlap` → `drive` on the first node → `collect push` on every node → `merge` → the post-run checkers, and exits non-zero if the drive or any checker failed. Use 3 nodes (one coordinator replica each) when failover matters. It asks for 8 CPUs and 16 GB per node with `OMP_NUM_THREADS=2` and no `--exclusive`, so it fits on shared nodes. Raft fsyncs every entry, so deployed state lives on node-local disk (`/tmp/$USER/dfl/<jobid>`) and only `collect` copies it to the shared file system. Chain dependent jobs with `--dependency=afterok:<ids>`.

**Thread sizing.** `os.cpu_count()` reports every core of a node even inside a small allocation, which oversubscribes the clients and makes every round miss its deadline. [cpus.py](../dfl/common/cpus.py) uses the process's CPU affinity and gives each client `usable_cpus // (n_clients + 1)` threads; an explicit `OMP_NUM_THREADS` always wins. E0 pins the same thread count on its emulated and deployed sides, because bit-identity needs the same floating-point reduction order.

**Where the published numbers ran.** Emulation grids, FedLoRA and the Raft simulator on a 2-GPU server; every deployed experiment on a shared SLURM CPU cluster (1 to 5 nodes). The run directories (configs, metrics, checker reports; no weights) are archived in the Hugging Face dataset `siddarthg44/dfl-results`: extract them into `runs/` and the scripts in `analysis/` regenerate every figure.

### Common problems

- **Job pending forever**: the nodes are busy or the request is too large; `squeue -u $USER -o "%i %T %r"` shows the reason.
- **Rounds keep missing deadlines on the cluster**: check thread oversubscription first (above), then that state is node-local.
- **A grid entry never runs**: a stale claim. `--claim` expires after 12 h or when the pid is dead on the same host; delete the file under `runs/_claims/` to free it sooner.
- **CUDA out of memory**: lower `emulation.chunk`; rerunning the grid retries only the failed entries.
- **Different hashes across machines**: bit-identity holds only for the same device and thread count; the batched trainer is allclose, not bit-identical.
