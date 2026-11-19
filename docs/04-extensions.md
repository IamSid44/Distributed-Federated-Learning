# 04. Extensions: async FedBuff, federated LoRA, gossip and SWIM, compression, unlearning

Goal G6 of the writeup lists extensions beyond the core system. All five are implemented and tested; their experiments (E10 to E14) are described in chapter [06](06-experiments-and-results.md).

| Extension | Experiment | Code |
|---|---|---|
| FedBuff asynchronous aggregation, emulated and deployed | E11 | [emulation/fedbuff.py](../dfl/emulation/fedbuff.py), [coordinator/server.py](../dfl/coordinator/server.py) |
| Federated LoRA on Qwen2.5 | E10 | [fedlora/](../dfl/fedlora/), [workloads.py](../dfl/workloads.py) |
| Client unlearning | E12 | [unlearning.py](../dfl/unlearning.py) |
| Update compression (FL uplink and CHOCO-gossip) | E13 | [plugins/compress.py](../dfl/plugins/compress.py) |
| Gossip learning and SWIM membership | E14 | [gossip/](../dfl/gossip/) |

## 4.1 FedBuff: buffered asynchronous aggregation

**Problem.** A synchronous round waits for its slowest member or throws its work away at the deadline.

**Idea** (Nguyen et al. 2022). A fixed number of clients (the **concurrency**) train at all times, each on whatever model version was current when it started. Finished updates go into a **buffer**; once `B` have arrived the server takes one step and the model **version** goes up. A finished client is immediately replaced, so nobody waits.

**Staleness.** An update started on version `v0` and arriving at version `v` has staleness `τ = v − v0`. It was computed for an older model, so it is discounted:

`w ← w + η_s · mean_weighted{ s(τ_i) · Δ_i },   s(τ) = (1 + τ)^(−a)`,  `a = async.staleness_exponent` (0.5).

Worked example: `B = 3`, three updates `Δ = 1` with equal weights and staleness `(0, 3, 8)`: discounts `1, 0.5, 0.333`, step `(1 + 0.5 + 0.333)/3 = 0.611` instead of 1.

**The discount scales the update, not its weight.** If the discount went into the averaging weight, a weighted mean would divide it back out whenever every buffered update is stale, and stale updates would count in full. (An earlier version did this, and accuracy oscillated by about ±3%.)

**Emulated** ([fedbuff.py](../dfl/emulation/fedbuff.py)): like-for-like with the synchronous federation: same sample weights, same fault model (`sim.slowdown`, `sim.dropout_prob`, `sim.crash`), same DP transforms and metrics rows. With `a = 0` and equal staleness a FedBuff step equals a FedAvg round over the same clients. Compare methods on the simulated clock, not on step counts.

**Deployed** (ported from the `deploy-mode` branch into [server.py](../dfl/coordinator/server.py)): every live client trains continuously on the newest committed model; each accepted update logs its `base_round` (the round it trained from); a round closes as soon as its buffer is full; later arrivals are told to resubmit to the next round, so the log never holds an input the aggregate missed (checker C3). The **leader** computes the discount from the logged `base_round`, so every replica recomputes the same aggregate and a client cannot skip its discount.

**Limits.** Plain mode only: SecAgg needs a synchronous cohort masking against the same peers, and validation rejects async with robust rules, SecAgg or grouping.

## 4.2 Federated LoRA

**LoRA** (Hu et al. 2022). Fine-tuning a large language model changes billions of parameters. LoRA freezes each weight matrix `W₀` (`d × k`) and learns a low-rank update `ΔW = B·A` (`B` is `d × r`, `A` is `r × k`, rank `r` of 4 to 16). For `d = k = 1024`, `r = 8`: 16,384 trainable numbers instead of 1,048,576. Clients send only `A` and `B`.

**Why averaging A and B separately is wrong.** We want `avg(B_i A_i)`; naive averaging computes `avg(B_i)·avg(A_i)`. Two clients with `B₁ = [1; 0], A₁ = [1, 0]` and `B₂ = [0; 1], A₂ = [0, 1]`: the wanted average is `[[0.5, 0], [0, 0.5]]`, naive gives `[[0.25, 0.25], [0.25, 0.25]]` (Frobenius error 0.5). The error grows as clients disagree, which is exactly the non-IID case. Naive runs log this `agg_error`.

| Method | Idea | Exact? | Bytes |
|---|---|---|---|
| `naive` | average `A` and `B` separately | no | `r · Σ(in + out)` each way |
| `ffa` (FFA-LoRA, Sun et al. 2024) | freeze `A` at a shared seeded init, train and average only `B`: the map is linear in `B` | yes | about half of naive |
| `flora` (FLoRA, Wang et al. 2024) | stack `[w₁B₁ ⋯ w_KB_K]` and `[A₁; ⋯; A_K]`: the product is exactly `Σ w_i B_i A_i`; merge into the base, fresh adapters next round; clients may use different ranks | yes | the download grows with the stack |
| `full` | full fine-tuning FedAvg | yes | the whole model |

The project has **two E10 setups** that share these rules but not their code path.

**(a) Dolly-15k emulation sweep** ([fedlora/run.py](../dfl/fedlora/run.py), PEFT). Qwen2.5-0.5B (sweep) and Qwen2.5-1.5B (headline), LoRA on all attention and MLP projections, Dolly-15k with its 8 instruction categories as domains, split `dirichlet`, `one_category` (client `i` holds only category `i mod 8`) or `iid`. It reuses the emulator's selector, deadline policy and seeds, and adds `fedlora.centralized=true` (one LoRA on all data, the reference) and heterogeneous FLoRA ranks (`fedlora.flora_ranks: [4, 8, 16]`). Metrics: perplexity per category (mean and worst), ROUGE-L, analytic bytes per round.

**(b) Flat adapters on 6 text domains, deployable** (ported from the `deploy-mode` branch: [fedlora/lora.py](../dfl/fedlora/lora.py), [textdomains.py](../dfl/fedlora/textdomains.py), [run_flat.py](../dfl/fedlora/run_flat.py); every setting under `fedlora.deploy.*`). Qwen2.5-0.5B-Instruct, LoRA on the attention projections (`q, k, v, o`), rank 8 by default. Client `i` holds one domain of `fedlora.deploy.domains`: `math` (GSM8K), `code` (MBPP), `medical` (PubMedQA), `encyclopedia` (WikiText), `dialogue` (UltraChat), `news` (AG News), so data is strongly non-IID. The adapter is one flat vector, so it travels through the ordinary deployment like any model:

- `run_flat` runs the whole federation in one process: methods `naive`, `ffa`, `flora`, `full` and `local` (each client trains alone, the no-federation reference).
- In a **deployed** run (`workload: fedlora`, [workloads.py](../dfl/workloads.py)) only `naive` and `ffa` are supported. The coordinator never loads the language model: `LoRASpec` builds the initial adapter from the model's config file alone. Each client trains in a **short-lived child process under a cross-process GPU lock** ([gpulock.py](../dfl/common/gpulock.py)): it loads the base model, trains one round, returns the delta and exits, so several clients share one GPU and an idle client holds no GPU memory. (Fixed on 18 Nov: the client's `should_stop` callback is stripped before the round context is sent to the child, `_picklable`; it could not be pickled and crashed every deployed FedLoRA client.)
- **Deployed-vs-emulated bit identity.** With the same config, `run_flat` produces the same final adapter bit for bit as the deployed run: `analysis/e10.py deployed` compares the emulated `adapter_sha256` with the deployed `final_model_sha256`. This is E0's guarantee carried over to LLM fine-tuning.

## 4.3 Gossip learning (D-PSGD, AD-PSGD, CHOCO) and SWIM

**Idea.** Remove the coordinator. Each node keeps its own model, trains locally and averages with a few **neighbours**. No single point of failure, but convergence depends on the communication graph.

**D-PSGD** (Lian et al. 2017): each step, node `i` takes local SGD steps, then replaces its model by a weighted average of its neighbours': `x_i ← Σ_j W_ij x_j`. `W` is the **mixing matrix**: nonzero only between neighbours, rows and columns summing to 1. **Metropolis weights** build one from the graph: `W_ij = 1/(1 + max(d_i, d_j))` for neighbours of degrees `d_i, d_j`, the rest on the diagonal. **AD-PSGD** (Lian et al. 2018) is the asynchronous form: a node averages pairwise with one random neighbour whenever it finishes.

**Spectral gap.** Repeated mixing pulls all nodes to the average; the disagreement shrinks per step by about `|λ₂|`, the second-largest eigenvalue magnitude of `W`. The **spectral gap** `1 − |λ₂|` is the speed. Worked example, ring of 4 (each weight 1/3): eigenvalues `1, 1/3, −1/3, 1/3`, gap 2/3. A ring of 10 has gap 0.127, a ring of 100 only 0.0013: rings mix very slowly as they grow, while a random 4-regular graph keeps a nearly constant gap (0.255 at 16 nodes, 0.157 at 64). That contrast is what E14 measures across `ring`, `torus`, `regular`, `exponential` and `complete` topologies ([topology.py](../dfl/gossip/topology.py)).

**Implementation** ([dpsgd.py](../dfl/gossip/dpsgd.py)) uses the same clients, splits, trainer and seeds as the FL emulator, with all node models as rows of one matrix trained in one batched pass. Logged per step: **consensus distance** `(1/n) Σ ‖x_i − x̄‖²`, messages and bytes per node, the current gap, and accuracy of the mean model and of sampled nodes.

**Churn and crashes.** Each step a node leaves with probability `leave_rate` and a departed one rejoins with `join_rate` (pulling a neighbour's model first), or scheduled `events` crash given nodes. `detect_steps` models how long membership needs to notice a departure. Until then, either exchanges with the departed node time out and the weight stays on the sender (the default), or, with `gossip.stale_mix: true`, the dead neighbour's **last model keeps being mixed in** (the `deploy-mode` branch's semantics, kept for the E14 crash study). After detection, `W` is rebuilt over the survivors.

**CHOCO-gossip** (Koloskova et al. 2019) compresses the exchange: each node keeps a public copy `x̂_i` its neighbours also track, sends only `C(x_i − x̂_i)`, and mixes `x_i ← x_i + γ Σ_j W_ij (x̂_j − x̂_i)`. With no compression and `γ = 1` this is plain `X ← W X`.

**SWIM** (Das et al. 2002) is how nodes know who is alive without a coordinator. Every protocol period a member pings the next member of a shuffled round-robin order (so everyone is probed within `n − 1` periods); no ack within `ping_timeout` triggers `indirect_k` indirect pings through other members; still nothing marks it **suspect**, and after `suspect_s` it is **dead**. A member that hears it is suspected **refutes** by raising its incarnation number. Membership updates ride piggybacked on pings. It is a pure state machine ([swim.py](../dfl/gossip/swim.py)), the same style as the Raft core, driven by a seeded discrete-event simulator ([swim_sim.py](../dfl/gossip/swim_sim.py)) that injects loss, crashes and churn and measures detection time, dissemination time and false positives. A deployable gRPC peer exists too (`python -m dfl.gossip.run --local N`).

Worked example (detection time): period 1 s, `suspect_s = 3`. A crashed node is probed within at most one full round-robin, marked suspect at the end of that period, and declared dead 3 s later, so detection takes the suspicion timeout plus up to a probing cycle.

## 4.4 Update compression

**Problem.** An update is as big as the model (6.65 MB for `mnist_cnn`). Compression shrinks the upload at some accuracy cost. A compressor is `compress(vec, state) -> (vec_hat, nbytes)`, where `nbytes` is the **exact** wire size of a real format ([compress.py](../dfl/plugins/compress.py)):

| Kind | Idea | Wire bytes | `d = 1,663,370` (dense 6,653,480) |
|---|---|---|---|
| `topk` | the `k` largest-magnitude coordinates | `4k + min(4k, ⌈d/8⌉)` (int32 indices or a bit mask) | 1%: 133,072 (50×) |
| `randk` | `k` random coordinates; receiver regenerates indices from a seed | `4k + 8` | 1%: 66,544 |
| `qsgd` | per 512-coordinate bucket a norm, per coordinate a sign and a `bits`-bit stochastic level (unbiased) | `4⌈d/512⌉ + ⌈d(bits+1)/8⌉` | 4 bits: 1,052,603 (6.3×) |
| `q8` | one scale `max|v|`, then a stochastically rounded signed byte per coordinate | `d + 4` | 1,663,374 (4×) |
| `sign` | one sign bit per coordinate plus the mean magnitude | `4 + ⌈d/8⌉` | 207,926 (32×) |

**Error feedback** (EF): the sender keeps what it did not send and adds it to the next update: `send = C(Δ_t + e)`, `e ← Δ_t + e − send`. Example with top-1: `Δ₁ = (0.9, −0.7)` sends `(0.9, 0)`, keeps `(0, −0.7)`; next `Δ₂ = (0.1, −0.4)` becomes `(0.1, −1.1)` and now the second coordinate is sent. Nothing is lost, only delayed.

**A finding worth reporting.** EF makes the *biased* compressors (top-k, sign) converge, but an *unbiased* compressor with large variance (rand-k scaled by `d/k`, QSGD at few bits) pours that variance into the residual, which blew up to about `10^11` after 400 steps at 2 bits. So with EF on, rand-k and QSGD switch to their **contraction** form (`compress.rescale`, chosen automatically), which is also what CHOCO needs.

In FL only the **uplink** is compressed, after the DP transforms, with a residual kept per client across rounds; in gossip the compressor is CHOCO's. Compression is plain mode only: SecAgg masks need dense vectors, and validation rejects the combination.

## 4.5 Client unlearning

**Problem.** A client asks to be forgotten. Three ways, from most to least exact:

1. **Retrain** from scratch without it: the gold standard, full cost.
2. **Exact rollback.** If the client first participated in round `j`, every model up to `w_j` was computed without it. Roll back to `w_j` and re-execute rounds `j..T` without the client. Because all randomness is keyed by `(seed, client, round)`, the result **equals the full retrain bit for bit**, at the cost of only the rounds since `j`. In a deployment the Raft log already names every round's model hash, so the checkpoints exist.
3. **FedEraser** (Liu et al. 2021), approximate. From the same checkpoint, replay only every `dt`-th round: the remaining clients train a short calibration to get a direction, the stored old update gives the length.

Worked example: `T = 30`, client joins at `j = 10`. Retrain: 30 rounds. Exact: 20 rounds (two thirds). FedEraser with `dt = 2`: 10 server steps with short calibration.

The forgotten client holds **canaries** (noise images with random labels), which a model can only fit by memorizing, so membership inference can see whether they are still remembered ([unlearning.py](../dfl/unlearning.py)).

## 4.6 Common confusions

- **Asynchronous is not "no rounds".** FedBuff still takes discrete server steps, triggered by arrivals.
- **LoRA averaging looks right and is wrong** unless `A` is shared (FFA) or adapters are stacked (FLoRA).
- **Gossip is not more private.** No server sees everything, but every neighbour sees your model.
- **Compression and SecAgg do not mix**, and EF fixes bias over time, not the immediate loss.
- **Exact unlearning is cheap only for late joiners.** A client present from round 0 forces a full retrain.
