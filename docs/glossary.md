# Glossary

Alphabetical. The number in brackets is the chapter that explains the term: [01](01-foundations.md), [02](02-raft-and-rounds.md), [03](03-privacy-and-robustness.md), [04](04-extensions.md), [05](05-codebase-and-operations.md), [06](06-experiments-and-results.md).

**A_t (accepted set)**: the clients whose updates were accepted in round t; a subset of the cohort S_t. [01]

**Abort (round)**: a round that ended without committing (fewer than K updates, a SecAgg takeover during key exchange, a non-finite aggregate); changes nothing; the retry gets a new round id. [01, 02]

**AD-PSGD**: asynchronous decentralized SGD: a node averages pairwise with one random neighbour whenever it finishes. [04]

**Agent**: the per-node supervisor that starts a node's processes and chaos proxies, restarts them per policy, and obeys the chaos engine. [05]

**ALIE**: "a little is enough": attackers send the benign mean minus z standard deviations, per coordinate. [03]

**Anti-entropy**: a blob node pulling the blobs it lacks from its peer, at start and every 30 s. [01]

**AppendEntries, RequestVote**: the Raft messages for replication (and heartbeats) and for elections. [02]

**ASR (attack success rate)**: fraction of triggered test inputs classified as the backdoor target. [03]

**at_phase**: a chaos-scenario trigger that fires once the leader logs a given phase event of a given round. [05]

**AUC**: for membership inference, the probability that a random member scores higher than a random non-member; 0.5 is chance. [03]

**Backdoor**: poisoning that makes the model misclassify inputs carrying a trigger while behaving normally otherwise. [03]

**base_round**: in deployed FedBuff, the round an update was trained from; logged with the accept so the leader computes its staleness. [04]

**Batched emulation**: training a whole cohort in one `torch.func.vmap` pass; allclose, not bit-identical, to the sequential trainer. [05]

**Blackhole, reject**: the two partition kinds of the chaos proxy: forward nothing (callers time out) or reset connections (callers see errors). [05]

**Blob store**: the data plane: two nodes storing models, updates and aggregates under their SHA-256. [01]

**Byzantine**: a participant that may behave arbitrarily, including lying and colluding. [01, 03]

**C1 to C10**: the post-run checkers: one leader per term, at-most-once counting, aggregate correctness, replica agreement, no late or stale accept, at least K inputs, no double share reveal, masked = plain sum, unmask after survivors committed, reproducibility across runs. [05]

**ChaosMark**: the Raft log entry recording that a failpoint fired, so no later leader fires it again. [02]

**Chaos proxy**: the userspace TCP proxy on every link that adds delay, bandwidth caps, loss-like stalls, resets or partitions; needs no root. [05]

**Chaos scenario**: a seeded YAML timeline of faults (`netem`, `partition`, `kill`, `pause`, `restart`, `heal`, `byzantine`) triggered by time, round or phase. [05]

**CheckQuorum**: a Raft leader that has not heard from a majority within an election timeout steps down. [02]

**CHOCO-gossip**: compressed gossip: nodes track public copies of neighbours' models and exchange compressed differences, mixed with step size γ. [04]

**Claim (grid, lane)**: a file (`--claim`) or directory (E10 lanes) created atomically before a run starts, so several workers share one list without doing a run twice. [05]

**Client drift**: local models moving toward their own optima on non-IID data, so their average is poor. [01]

**Client-level DP**: DP protecting a whole client with all its data. [03]

**Cohort (S_t)**: the clients selected for round t. [01]

**CommandRejected, NotLeader, ProposeTimeout**: the three ways a proposal can fail: committed but refused by the state machine; leadership lost; outcome unknown. [02]

**Commit (Raft)**: an entry stored on a majority, with an entry of the leader's current term at or after it; permanent. [02]

**Commit (round)**: a round whose result became the new global model. [01, 02]

**Content addressing**: naming an object by the hash of its bytes. [01]

**Contraction compressor**: a compressor with `E‖C(v) − v‖² ≤ (1 − δ)‖v‖²`; the form rand-k and QSGD take under error feedback and CHOCO. [04]

**Control plane, data plane**: the small, consistent Raft log of ids and hashes vs the bulk blob store. [01]

**Crash-stop, crash-recovery**: a process stops forever; or restarts with what it wrote to disk. [01]

**Cross-entropy**: the classification loss `−ln(p_true)`. [01]

**Dashboard**: `python -m dfl.obs.dashboard`: cluster grid, phase timeline with chaos overlay, accuracy and ASR, checker board; live or replay. [05]

**Deadline (T)**: time after which updates are rejected as late; one extension if fewer than K arrived. [01]

**Determinism**: same inputs give the same outputs bit for bit. [01]

**Dirichlet(α)**: distribution over proportions; small α gives very skewed label splits. [01]

**Distributed DP**: each client adds noise of variance `σ²C²/K` before masking. [03]

**D-PSGD**: decentralized SGD: local steps plus averaging with neighbours through a mixing matrix. [04]

**Dropout (SecAgg)**: a client that shared keys but did not upload; set D. [03]

**E (local epochs)**: passes over the local data per round. [01]

**E0 to E14, WS0, RAFT**: the experiments. E13 is update compression, E14 is gossip learning and SWIM. [06]

**Election timeout**: how long a follower waits without a leader before starting an election (1 to 2 s deployed, 150 to 300 ms in the simulator). [02]

**Emit**: `dfl.obs.emit.emit(stream, **fields)`: a non-blocking one-line JSON event, written locally and pushed to the collector. [05]

**Emulation, deployment**: one process with virtual clients and a simulated clock; real processes over gRPC. [05]

**Epoch**: one pass over the local data. [01]

**Error feedback**: keeping what compression dropped and adding it to the next update. [04]

**ε, δ (DP)**: the privacy loss bound (smaller is more private) and the probability the bound fails. [03]

**Failpoint**: a deliberate leader exit at an exact point of an exact round, recorded first as a committed ChaosMark. [02]

**Feasibility check (SecAgg+)**: before any unmask request, the leader verifies the survivors can rebuild every needed secret. [03]

**FedAvg**: the sample-weighted mean of client updates, applied with `server_lr`. [01]

**FedBuff**: asynchronous buffered aggregation; stale updates are discounted by `(1 + τ)^(−a)`. [04]

**FedEraser**: approximate unlearning by calibrated replay of stored updates. [04]

**FedProx**: FedAvg with a proximal term `(μ/2)‖w − w_t‖²` in the client loss. [01]

**Fence**: the pair (term, round_id) on round messages; receivers reject older ones. [01, 02]

**FFA-LoRA, FLoRA**: exact federated LoRA: freeze A and average only B; or stack the adapters. [04]

**Fixed point**: integers scaled by 2^s, so sums are exact and order-independent. [01, 03]

**FLTrust**: trust-weighting updates by cosine similarity to an update the server computes on a clean root set. [03]

**Flat adapter**: the deployable FedLoRA path (`fedlora.deploy.*`): the LoRA adapter as one flat vector sent through the normal deployment. [04]

**GPU lock**: a cross-process file lock (`dfl.common.gpulock`) letting several deployed LoRA clients take turns on one GPU. [04]

**Gradient inversion**: reconstructing training data from an update. [03]

**g (group size)**: clients whose updates are summed under SecAgg before the server sees anything. [03]

**Harary graph**: the k-regular ring-like graph used as the SecAgg+ masking graph. [03]

**Idempotent**: doing it twice equals doing it once. [01]

**IID, non-IID**: clients' data distributed alike, or not. [01]

**Incarnation (SWIM)**: a member's own counter; raising it refutes a false suspicion. [04]

**K (minimum participation)**: a round commits only with at least K accepted updates. [01]

**Krum, Multi-Krum**: robust rules keeping the input(s) closest to their neighbours; `krum_guarantee` is logged false when inputs are not above `2f + 2`. [03]

**Lane (E10)**: one FedLoRA worker per GPU that claims grid entries with `mkdir` and retries failed ones. [05]

**Live checkers**: incremental checkers and liveness monitors on the event stream; verdicts pass, fail, inconclusive or n/a. [05]

**LoRA**: low-rank adaptation: train `ΔW = BA` with small rank r on a frozen model. [04]

**Majority, quorum**: more than half the nodes; any two majorities intersect. [01]

**Mask (pairwise, self)**: a shared pseudo-random vector one client of a pair adds and the other subtracts; a client's own extra mask from seed b. [03]

**Membership inference (MIA)**: deciding whether a sample or client was in training; loss-threshold or shadow-model attack. [03]

**Metropolis weights, mixing matrix, spectral gap**: how gossip neighbours are weighted, the matrix W of those weights, and `1 − |λ₂(W)|` (bigger mixes faster). [04]

**No-op barrier (`wait_ready`)**: a new leader acts only after its election no-op has committed and everything before it is applied. [02]

**Noise multiplier (σ)**: DP noise standard deviation divided by the clip norm C. [03]

**NormClip**: robust rule clipping each input to a norm bound before averaging. [03]

**Phase (round)**: keys, collecting, survivors_committed, aggregated, committed, aborted; each failpoint location also emits a `phase` event. [02]

**Plan (plan.json)**: the description of a deployed run: nodes, processes, restart policies, proxy links, routes. [05]

**Poisoned group**: a SecAgg group holding at least one attacker; probability about `1 − (1 − f)^g`. [03]

**QSGD, q8, sign, top-k, rand-k**: the update compressors. [04]

**Raft**: the consensus algorithm replicating the coordinator's log. [02]

**RDP**: Rényi differential privacy, used to add up privacy loss over rounds. [03]

**Registry**: `experiments/registry.yaml`, mapping experiment IDs and variants to steps; run by `python -m dfl.exp`. [05]

**RevealStore**: a client's persistent record of which share type it revealed per (round, peer). [03]

**Round**: one cycle of select, train, collect, aggregate, commit. [01]

**Routes (`DFL_ROUTES`)**: the map from logical addresses to local proxy ports, used on every outgoing dial. [05]

**S, D, U1 to U3 (SecAgg)**: survivors, dropouts, and the client sets after protocol rounds 0, 1, 2. [03]

**Safe vs live**: nothing bad happens vs something good eventually happens. [01, 06]

**SecAgg, SecAgg+**: secure aggregation (semi-honest Bonawitz) and its sparse-graph variant with degree `k = 2⌈log2 n⌉`. [03]

**Semi-honest (honest-but-curious)**: follows the protocol but tries to learn more. [03]

**server_lr**: the server learning rate multiplying the averaged update. [01]

**SGD, mini-batch, learning rate**: gradient descent on small random batches; the step size η. [01]

**Shamir secret sharing**: t-of-n sharing through a random polynomial. [03]

**Shard (grid)**: slice i of n of a grid's fixed run order (`--shard i/n`). [05]

**Spectral gap**: see Metropolis weights. [04]

**Staleness (τ)**: server steps that passed while an asynchronous update was trained. [04]

**State machine replication**: replicas applying the same deterministic commands in the same order. [01]

**Straggler**: a slow client. [01]

**SWIM**: membership and failure detection by random pings, indirect pings, suspicion and piggybacked updates. [04]

**Term (Raft)**: logical election epoch; at most one leader per term; the fencing token. [02]

**Trimmed mean**: per-coordinate mean after dropping the extremes. [03]

**Unlearning**: removing a client's influence: retrain, exact rollback, or FedEraser. [04]

**Vote-disruption guard**: ignore RequestVote while a live leader is known (Raft paper section 6). [02]

**Workqueue**: `scripts/server/workqueue.py`: turns registry variants into commands that several grid workers share through claims. [05]
