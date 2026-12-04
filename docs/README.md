# Documentation: start here

The project's documentation, written for someone who knows basic Python but not machine learning, Raft, cryptography or differential privacy. Every chapter follows one pattern: intuition, one small worked example with numbers, how this repository implements it (with links to the code), and a few common confusions.

## The project in one page

Many clients (phones, hospitals, laptops) each hold private data. We want one shared model without moving the data. A coordinator sends the current model to a group of clients, each trains on its own data and sends back an **update**, and the coordinator averages the updates into a new model. That is **federated averaging** (FedAvg).

The averaging is easy. The project is about the four distributed-systems problems around it, each solved with a classic mechanism, checked automatically on every run, and broken on purpose:

1. **The coordinator can crash.** It is replicated three times with **Raft**; the round lifecycle is a replicated state machine, every message is fenced by `(term, round)`, and a new leader resumes a half-finished round from the log without counting anything twice.
2. **Updates leak private data.** **Secure aggregation** (Bonawitz, and the logarithmic-cost SecAgg+) lets the coordinator learn only the sum; the set of survivors is committed through Raft before unmasking so a failover cannot leak an update. **Differential privacy** bounds what the sum reveals.
3. **Clients can cheat.** **Byzantine-robust** aggregators (median, trimmed mean, Krum, FLTrust) fight backdoors, and the group size trades this robustness against secure aggregation's privacy.
4. **Clients are slow, flaky and different.** Deadlines, a minimum participation `K`, non-IID data, asynchronous FedBuff.

Around this core: federated LoRA fine-tuning of a language model, gossip learning without any coordinator (with SWIM membership), update compression, and unlearning. Everything is our own code (no FL framework); libraries supply primitives only (PyTorch, gRPC, `cryptography`, Opacus, Hugging Face).

The same plugins run in two modes: **emulation** (one process, many virtual clients, simulated clock, for big sweeps) and **deployment** (real processes over gRPC, on one machine, a SLURM cluster or LAN machines, with a userspace chaos proxy on every link). E0 shows both give bit-identical models.

## How the pieces fit

```mermaid
flowchart LR
    subgraph CL["Clients (N processes)"]
      C1["client: train, clip, noise, mask"]
    end
    subgraph CP["Control plane: 3 coordinator replicas"]
      L["Raft leader: drives rounds,<br/>round state machine"] --- F["2 followers"]
    end
    subgraph DP["Data plane"]
      B["2 blob nodes:<br/>models and updates by SHA-256"]
    end
    C1 -- "RoundStart / SubmitUpdate / SecAgg<br/>(ids, hashes, fence term+round)" --> L
    C1 -- "PutBlob / GetBlob" --> B
    L -- "read updates, write model" --> B
    X["chaos proxy on every link<br/>+ per-node agents<br/>(kill, pause, delay, partition)"] -.-> CL
    X -.-> CP
    O["events -> live checkers, dashboard;<br/>post-run checkers C1-C10"] -.-> CP
```

## Reading order

| # | File | What you learn |
|---|---|---|
| 01 | [01-foundations.md](01-foundations.md) | Model, loss, SGD; FedAvg with sample weighting and `server_lr`; non-IID data, Dirichlet, client drift, FedProx; deadlines and `K`; failure models, quorums, replication, idempotency, fencing, content addressing, determinism |
| 02 | [02-raft-and-rounds.md](02-raft-and-rounds.md) | Raft elections, replication, the commit rule, CheckQuorum and the vote-disruption guard, the no-op barrier; the round state machine; failover; failpoints; the randomized Raft simulator |
| 03 | [03-privacy-and-robustness.md](03-privacy-and-robustness.md) | Secure aggregation and SecAgg+; attacks and robust aggregators; the group-size trade-off; DP-FedAvg, central vs distributed noise, accounting; membership inference and gradient inversion |
| 04 | [04-extensions.md](04-extensions.md) | FedBuff (emulated and deployed), federated LoRA (Dolly sweep and deployed flat adapters), gossip learning and SWIM, compression with error feedback, unlearning |
| 05 | [05-codebase-and-operations.md](05-codebase-and-operations.md) | Package map, one round through the code, how a deployed run is launched and checked, the chaos proxy and scenarios, live checkers and dashboard, running grids and deployments at scale |
| 06 | [06-experiments-and-results.md](06-experiments-and-results.md) | Every experiment E0 to E14, the determinism check under chaos and the Raft simulator: question, setup, command, what to expect and why, results |
| | [glossary.md](glossary.md) | Every term, alphabetical |

In a hurry: 01 part B, then 02 sections 2.6 to 2.9, then 03 part A, then 05 section 5.9, then 06.

## Notation

| Symbol | Meaning |
|---|---|
| `t`, `round_id` | round number; every attempt, aborted or not, gets a new one |
| `w_t` | global model (one flat vector) at the start of round `t` |
| `P` | number of parameters (`mnist_cnn` 1,663,370; `small_cnn` 114,314) |
| `N` | clients in the federation |
| `S_t`, `A_t` | selected cohort; accepted updates (`A_t ⊆ S_t`) |
| `n_k`, `Δ_k` | client `k`'s sample count and update `w_local − w_t` |
| `E`, `K`, `T` | local epochs; minimum participation; round deadline |
| `g` | secure-aggregation group size |
| `t_sh`, `k` | Shamir threshold; SecAgg+ graph degree `2⌈log2 n⌉` (not `K`) |
| `C`, `σ`, `ε`, `δ` | DP clip norm, noise multiplier, privacy budget, failure probability |
| `f` | fraction of Byzantine clients |

## Conventions

- Code links are relative to this folder, for example [server.py](../dfl/coordinator/server.py). Search for a function name rather than trusting a line number.
