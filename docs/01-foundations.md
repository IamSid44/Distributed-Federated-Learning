# 01. Foundations: machine learning, federated learning, distributed systems

This chapter gives you exactly the background the later chapters use, and nothing more. Part A is machine learning, part B is federated learning (FL), part C is the distributed-systems vocabulary. Every term is defined before it is used.

---

## Part A. Machine learning in one sitting

### A.1 A model is a function with adjustable numbers

A **model** is a function `f(x; w)` that turns an input `x` (an image) into an output (one score per class). Its shape is fixed; the long list of adjustable numbers `w` are its **parameters** (weights). Their count is `P`.

Smallest example: `f(x; w) = w·x`. With `w = 2`, `f(3) = 6`. **Training** means choosing `w` so the outputs are what we want.

The main models here ([models.py](../dfl/plugins/trainers/models.py)):

| Model | Used for | P |
|---|---|---|
| `mnist_cnn` (the McMahan et al. CNN) | MNIST specification runs (E0 to E4) | 1,663,370 |
| `small_cnn` | E5, E6, E8, E9 (MNIST), E11, E12 | 114,314 |
| `cifar_gn_cnn` (GroupNorm, no BatchNorm) | every CIFAR-10 grid | about 190,000 |
| `femnist_cnn` | FEMNIST (62 classes) | |

All parameters live in one flat vector of 32-bit floats ([flat.py](../dfl/common/flat.py)), so `mnist_cnn` is `1,663,370 × 4 = 6.65 MB`. That is the size of every model or update message.

### A.2 Loss: how wrong the model is

For classification the model outputs one number per class (**logits**). **Softmax** turns them into probabilities: `p_i = exp(z_i) / Σ_j exp(z_j)`. The **cross-entropy loss** of one example is `−ln(p_true)`.

Worked example: logits `(2.0, 1.0, 0.1)` give probabilities `(0.659, 0.242, 0.099)`. If the true class is 0 the loss is `−ln 0.659 = 0.417`; if it is class 1, `−ln 0.242 = 1.417`. Confident and right gives a small loss. Training minimizes the average loss over the data.

### A.3 Gradient descent and SGD

The **gradient** says, for each parameter, how much the loss rises if that parameter grows a little. PyTorch computes it automatically (`loss.backward()`). **Gradient descent** repeats `w ← w − η · gradient`, where `η` is the **learning rate**.

Worked example: loss `(w − 3)²`, gradient `2(w − 3)`, start `w = 0`, `η = 0.1`. Steps: `0 → 0.6 → 1.08 → 1.464 ...`; each step closes 20% of the remaining gap to 3. Too large an `η` overshoots, too small is slow.

**Stochastic gradient descent (SGD)** estimates the gradient on a small random **mini-batch** (here 32 samples) instead of the whole data set. One gradient step is a **step**; one pass over a client's data is an **epoch**. A client with 12,000 samples does `12,000 / 32 = 375` steps per epoch.

**What a client returns** is not its new weights but its **update** `Δ = w_local − w_global` ([sgd.py](../dfl/plugins/trainers/sgd.py)). Differences are what we average, clip, mask and compare later.

### A.4 Accuracy, test set, overfitting

**Accuracy** is the fraction of examples whose highest-probability class is the true one. It is always measured on a **test set** that training never touched. **Overfitting** means low training loss but poor test accuracy: the model memorized. Membership inference (chapter [03](03-privacy-and-robustness.md)) exploits exactly this gap.

A **CNN** (convolutional neural network) slides small learned filters over the image, applies ReLU (sets negatives to 0), shrinks the image with pooling, and ends with fully connected layers giving one logit per class. None of the models uses BatchNorm, on purpose: its running statistics are extra state that is not part of the update and that the batched trainer (`vmap`) cannot handle. The CIFAR model uses GroupNorm instead.

### A.5 The data sets

| Data set | Content | Classes | Role |
|---|---|---|---|
| MNIST | 28×28 handwritten digits, 60k train / 10k test | 10 | Specification baseline. Too easy: almost everything reaches 98 to 99% |
| CIFAR-10 | 32×32 colour photos, 50k / 10k | 10 | The real benchmark: the GroupNorm CNN plateaus near 70%, leaving room to separate methods |
| FEMNIST | handwritten characters, naturally split by writer (LEAF) | 62 | Natural non-IID data: one writer is one client. The grid uses the first 400 writers (`femnist400`) |

Loaders: [datasets.py](../dfl/data/datasets.py), [femnist.py](../dfl/data/femnist.py). Datasets are cached in `datasets/` (or `$DFL_DATA`).

---

## Part B. Federated learning

### B.1 One round of FedAvg

Data stays on the clients; the **model** travels. **FedAvg** (McMahan et al. 2017) runs in **rounds**:

```mermaid
sequenceDiagram
    participant C as Coordinator
    participant A as Client A
    participant B as Client B
    participant D as Client D (slow)
    Note over C: Round t: pick cohort S_t, set deadline T
    C->>A: model w_t
    C->>B: model w_t
    C->>D: model w_t
    Note over A,B: E local epochs on private data
    A-->>C: update Δ_A (n_A samples)
    B-->>C: update Δ_B (n_B samples)
    D--xC: too late, rejected
    Note over C: accepted A_t = {A, B}; commit if |A_t| >= K
    C->>C: w_{t+1} = w_t + server_lr · weighted mean of Δ
```

1. The coordinator **selects** a **cohort** `S_t` and sends it `w_t`.
2. Each client trains `E` local epochs and returns `Δ_k` and its sample count `n_k`.
3. Updates that arrive before the **deadline** `T` are **accepted** (`A_t ⊆ S_t`); later ones are rejected as late.
4. If at least `K` updates were accepted, the round **commits** a new model; otherwise it **aborts** and is retried under a new round id.

### B.2 The averaging rule

The repo averages updates, weighted by sample count, and applies the result with a server learning rate:

`Δ = Σ_{k∈A_t} n_k Δ_k / Σ_{k∈A_t} n_k`,  `w_{t+1} = w_t + server_lr · Δ`  (`server_lr = 1` by default).

With `server_lr = 1` this equals averaging the clients' models `w_t + Δ_k` with weights `n_k / Σ n_k`.

Worked example, one-parameter model, `w_t = 10`:

| Client | n_k | Δ_k |
|---|---|---|
| 1 | 100 | +1 |
| 2 | 300 | +2 |
| 3 | 600 | +4 |

Weighted: `(100·1 + 300·2 + 600·4) / 1000 = 3.1`, so `w_{t+1} = 13.1`. Unweighted: `(1 + 2 + 4)/3 = 2.33`, so `12.33`. Weighting makes every *sample* count equally (client 3 holds 60% of the data); uniform weighting makes every *client* count equally.

In the repo: the aggregator returns the weighted mean ([fedavg.py](../dfl/plugins/aggregators/fedavg.py)), the coordinator does `model + server_lr * agg` ([server.py](../dfl/coordinator/server.py)). Config `aggregation.weighting: samples | uniform`. A deployed coordinator recomputes the weight a client should report and answers `REJECTED_CONFLICT` if it differs ([workloads.py `expected_weight`](../dfl/workloads.py)).

### B.3 Non-IID data and the Dirichlet split

**IID** (independent and identically distributed) means every client's data looks like a random sample of the whole. Real federations are **non-IID**. The repo builds non-IID splits ([split.py](../dfl/data/split.py)):

| Split | How |
|---|---|
| `iid` | shuffle and deal equally |
| `dirichlet` (α) | for each class, the share each client gets is drawn from a Dirichlet(α) distribution |
| `pathological` ("two-class") | sort by label, cut into shards, give each client 2 shards |
| `quantity` (β) | IID labels, but client sizes Dirichlet(β)-skewed |
| `natural` | FEMNIST: one writer per client |

A Dirichlet(α) draw is a list of proportions summing to 1; small α makes it lopsided. Share of one class over 4 clients, typical draws: α = 100 gives `0.25, 0.25, 0.27, 0.23` (practically IID); α = 0.5 gives `0.42, 0.35, 0.07, 0.16`; α = 0.1 gives `0.06, 0.00, 0.94, 0.00` (one client holds nearly the whole class).

### B.4 Client drift and FedProx

With non-IID data each client's loss has its own minimum, and many local steps walk every client toward *its own* optimum. Their average is not the optimum of the combined data: **client drift**.

Worked example: client A's loss `w²` (minimum at 0), client B's loss `0.1·(w − 10)²` (minimum at 10). The global objective (their average) is minimized at `w = 0.909`, loss 4.55. If both clients train to convergence each round, the server averages 0 and 10 and sits at `w = 5` forever, loss 13.75, three times worse. Fewer local steps drift less, at the price of more rounds.

**FedProx** (Li et al. 2020) adds a leash to the client loss: `+ (μ/2)·‖w − w_t‖²`, penalizing distance from the round's starting model. It is one line in [sgd.py](../dfl/plugins/trainers/sgd.py) (`train.prox_mu > 0`); the server side is plain FedAvg.

### B.5 Bytes per round

Each selected client downloads the model and uploads an update of the same size:

`bytes_per_round = 2 · P · 4 · |S_t|`.

For `mnist_cnn` and 5 clients: `2 × 1,663,370 × 4 × 5 = 66.5 MB`, exactly what E1 logs.

### B.6 Stragglers, deadlines and minimum participation K

A **straggler** is a slow or dead client. The round policy ([round_policy.py](../dfl/core/round_policy.py)):

1. Pick a deadline `T`: `fixed`, or `adaptive` = `clamp(mult × median of recent client times, min_s, cap_s)`.
2. At `T`, if `|A_t| ≥ K`, commit. A round also closes **early** once every cohort member is in.
3. If fewer than `K`, extend the deadline **once** by `T × extension_frac` (0.5). Then commit if `|A_t| ≥ K`, else **abort** and reopen under a new round id with a fresh cohort.
4. Anything after the final deadline gets `REJECTED_LATE`: wasted work.

Worked example, `K = 3`, `T = 15 s`, five clients arriving at `6, 7, 8, 19, ∞` s:

- At 15 s three are in: commit. Client 4 is late, client 5 missing.
- With `K = 4`: only 3 at 15 s, extend to 22.5 s; client 4 (19 s) makes it, commit.
- If client 4 needed 31 s: still 3 at 22.5 s, abort and retry.

That last case is E4's stall: with `K = 4`, a 5× straggler and one crash, no attempt can ever reach `K`. The system stays **safe** (nothing wrong is committed) but is not **live** (no progress).

Under secure aggregation there is a second threshold (the Shamir threshold, chapter [03](03-privacy-and-robustness.md)); the effective minimum is the larger of the two.

### B.7 Common confusions

- **Epoch vs round.** An epoch is one pass over *one client's* data; a round is one cycle of the federation and contains `E` epochs on each selected client.
- **Selected vs accepted.** Averaging, weights and `|A_t| ≥ K` refer to the accepted set `A_t`, never to the cohort `S_t`.
- **Aborted is not failed.** An aborted round changes nothing; only the round-id counter moves on.
- **`K` is not the cohort size.** The cohort can be larger than `K` (over-selection), so stragglers can be dropped.
- **High MNIST accuracy says little.** Nearly every method reaches 98 to 99% on MNIST; that is why the CIFAR-10 reruns exist.

---

## Part C. Distributed-systems vocabulary

### C.1 Processes, messages, failure models

A **process** is a running program (a coordinator replica, a client, a blob node). Processes talk only by **messages**, which can be delayed, dropped, duplicated or reordered, and the sender usually cannot tell which happened. A **failure model** says which misbehaviour we promise to tolerate:

| Model | A faulty process... | Typical protection |
|---|---|---|
| Crash-stop | works, then stops forever | replicate, majority quorum |
| Crash-recovery | crashes and restarts with what it wrote to disk | fsync state before replying |
| Omission | sometimes loses messages | retries, timeouts |
| Byzantine | does anything, including lying | robust aggregation, much more cost |

This project: coordinators are crash-recovery (3 replicas, safe under any number of failures, live while 2 of 3 can talk); clients may crash, stall, rejoin, and up to 30% may be Byzantine; the network may delay, drop, reorder and partition. Out of scope: a lying coordinator, fake identities (Sybil), side channels.

### C.2 Timeouts: slow and dead look the same

No reply might mean dead, slow, partitioned or a lost reply. A **timeout** is a guess ("act as if it is dead"), and it can be wrong. Timeouts in this repo ([config.py](../dfl/config.py) `deploy`): clients heartbeat every 2 s and count as dead after 6 s of silence; client RPCs time out after 5 s and retry 3 times with jittered exponential backoff; a Raft follower that hears no leader for a random 1 to 2 s starts an election. The round deadline is a timeout too.

### C.3 Quorums

A **quorum** is a set large enough that any two quorums overlap. A **majority** (`⌊n/2⌋ + 1`) is the usual quorum. With 3 nodes the majorities are `{A,B}`, `{B,C}`, `{A,C}`, and every pair shares a node, so anything stored on a majority is seen by every later majority. `2f + 1` nodes tolerate `f` crashes, and a minority partition can never make progress, which prevents two leaders acting at once ("split brain").

### C.4 State machine replication

Model the service as a **deterministic state machine**: `new_state = apply(state, command)`. Replicas that start equal and apply the same commands in the same order stay equal. So replication reduces to agreeing on one ordered **log**, which is what Raft does (chapter [02](02-raft-and-rounds.md)). Here the state machine is the **round lifecycle** ([state.py](../dfl/coordinator/state.py)): "round 7 open with this cohort", "c003's update (hash h) accepted", "round 7 committed with model hash m". Its `apply` uses no clock, randomness or I/O.

### C.5 Idempotency

An operation is **idempotent** if doing it twice equals doing it once. Retries are only safe on idempotent operations; "exactly once" is really at-least-once delivery plus idempotent processing. Examples: a client resubmits the same `(round, client, update_hash)` and gets `DUPLICATE`, changing nothing (a different hash for the same round and client gets `REJECTED_CONFLICT`); storing the same bytes in the blob store is a no-op.

### C.6 Fencing tokens

**Scenario.** Leader L1 freezes for a few seconds; the others elect L2; L1 wakes up still believing it leads. A **fencing token** is an ever-increasing number attached to every command, and receivers reject anything older than the newest they have seen. Raft's **term** is such a number.

Every round message carries a **fence** `(term, round_id)` ([fl.proto](../dfl/proto/fl.proto)). A client remembers (on disk) the highest term it has seen and ignores older coordinators. A coordinator rejects an update fenced with an older term (`REJECTED_STALE_TERM`) or for a round that is not open (`REJECTED_LATE`).

Worked example: L1 (term 3) opened round 7 and froze. L2 wins term 4 and continues round 7. L1 wakes and sends `RoundStart(fence 3/7)`: every client that has seen term 4 drops it, and L1 cannot commit anything because a majority has moved to term 4. The `round_id` half stops an update trained for round 7 from counting in round 8.

### C.7 Content addressing

A **hash** such as SHA-256 maps any bytes to a 64-hex-character fingerprint; any change to the input changes it completely. **Content addressing** names each stored object by its hash. Consequences used everywhere: writes are idempotent, reads are verified (a corrupt blob is detected), the Raft log stores a 64-character hash instead of a 6.65 MB model, and "two leaders computed the same aggregate" becomes "the hashes are equal".

The **blob store** ([store.py](../dfl/blobstore/store.py), [service.py](../dfl/blobstore/service.py)) has two nodes. A write goes to one node, which forwards it to its peer; a write that reached only one node is accepted as "degraded". A node that restarts pulls missing blobs from its peer (**anti-entropy**, at start and every 30 s), and a read that misses repairs itself. So the effective write quorum is 1: a blob is lost only if its single holder loses its disk before the peer copies it.

### C.8 Control plane and data plane

Deciding and moving bulk data are separated (as in the Google File System):

```mermaid
flowchart LR
    subgraph CP["Control plane: small, strongly consistent"]
        L["Leader (Raft)"] --- F1["Follower"]
        L --- F2["Follower"]
    end
    subgraph DP["Data plane: big, content addressed"]
        B1["Blob node 1"] --- B2["Blob node 2"]
    end
    C["Clients"] -- "RoundStart / SubmitUpdate: ids and hashes" --> L
    C -- "PutBlob / GetBlob: model and update bytes" --> B1
    L -- "reads updates, writes models" --> B1
```

A client uploads its update to a blob node first, then tells the leader "my round-7 update has hash h"; the leader checks the blob exists and logs only the hash.

### C.9 Determinism and fixed-point arithmetic

When a leader dies after logging "round 7 aggregated, result hash h", the next leader recomputes the aggregate and must get exactly `h`. That requires bit-for-bit **determinism**:

| Source of non-determinism | Fix |
|---|---|
| float addition depends on order | convert each weighted update to integers `round(x · 2^24)`, sum integers (order-independent), convert back once, inputs sorted by client id ([fixedpoint.py](../dfl/common/fixedpoint.py)) |
| random numbers | never global state: every draw comes from `derive_seed(root_seed, purpose, client, round)` ([seeds.py](../dfl/common/seeds.py)) |
| GPU kernels, thread counts | deterministic algorithms; same device and same intra-op thread count on both sides when bit-identity is claimed (E0) |
| wall clock | not used inside the state machine; deadlines are logged values |

E0's payoff: emulation (one process) and deployment (separate processes over gRPC) give bit-identical models.

### C.10 gRPC in one paragraph

**gRPC** calls a function on another machine; messages are **Protocol Buffers** described in `.proto` files ([fl.proto](../dfl/proto/fl.proto), [raft.proto](../dfl/proto/raft.proto), [gossip.proto](../dfl/proto/gossip.proto)). Three call shapes appear: unary (`Join`, `SubmitUpdate`, Raft `AppendEntries`), server streaming (`Subscribe`: the leader pushes `RoundStart`, `UnmaskRequest`, `RoundCommitted`; `GetBlob` returns chunks) and client streaming (`PutBlob` sends 1 MB chunks). Generated stubs are not committed: run `python scripts/gen_proto.py` after cloning.

### C.11 Common confusions

- **Replication is not consensus.** Three copies do not say which one wins when they disagree.
- **A timeout is not proof of death.** The "dead" client may still submit; fencing and idempotency make that harmless.
- **A leader is not an authority.** It is only the node that believes it holds the highest term; followers and clients check terms themselves.
- **Hashes give integrity, not secrecy.** Hiding updates is secure aggregation's job.
