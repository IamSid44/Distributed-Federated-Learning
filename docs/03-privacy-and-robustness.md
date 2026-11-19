# 03. Privacy and robustness: secure aggregation, Byzantine clients, differential privacy

An update `Δ_k` is a function of a client's private data, and attacks can turn it back into training images. This chapter covers three layers on top of FedAvg:

- **Secure aggregation (SecAgg)** hides each individual update from the server; it learns only the sum.
- **Byzantine robustness** limits what cheating clients can do to the model. It needs to *look at* individual updates, so it conflicts with SecAgg; the group size `g` is the dial between them.
- **Differential privacy (DP)** bounds what the sum, and the final model, reveal about any one client.

At the end, two attacks measure what an attacker actually gets: membership inference and gradient inversion.

---

## Part A. Secure aggregation

The protocol is the semi-honest version of Bonawitz et al. (CCS 2017), plus the sparse-graph SecAgg+ of Bell et al. (CCS 2020).

### A.1 Masks that cancel in the sum

Work modulo `M = 2^32` (arithmetic wraps like a 32-bit unsigned integer). Adding a uniformly random `r` to `x` hides `x` completely: `(x + r) mod M` is uniform whatever `x` is (a one-time pad).

SecAgg picks the random numbers so they **cancel in the sum**. Every pair of clients `(i, j)` agrees on a secret mask `m_ij`; the smaller id adds it, the larger id subtracts it ([protocol.py `_sign`](../dfl/secagg/protocol.py)):

`y_i = x_i + Σ_{j>i} m_ij − Σ_{j<i} m_ij  (mod 2^32)`.

Worked example with `x = (5, 7, 9)` and masks `m12 = 4,000,000,000`, `m13 = 123,456,789`, `m23 = 3,000,000,000`:

| Client | Upload `y_i` (mod 2^32) | How |
|---|---|---|
| 1 | 4,123,456,794 | `5 + m12 + m13` |
| 2 | 3,294,967,303 | `7 − m12 + m23`, plus `2^32` |
| 3 | 1,171,510,516 | `9 − m13 − m23`, plus `2^32` |

Each upload looks random. Their sum is `8,589,934,613 = 2 · 2^32 + 21`, so mod `2^32` the server gets `21 = 5 + 7 + 9` without seeing any input. (Real masks are vectors as long as the model, expanded from a 32-byte shared seed by a pseudo-random generator.)

### A.2 The dropout problem, and Shamir sharing

If client 3 crashes after the masks were agreed but before uploading, `y1 + y2 ≡ 3,123,456,801`, not 12: the masks `m13 + m23` never got cancelled. The server could fix it if it learned client 3's secret key and recomputed those masks, but only if 3 really dropped, and without trusting any one client to hold the key.

**Shamir secret sharing** (`t`-of-`n`) splits a secret into `n` shares; any `t` rebuild it, fewer reveal nothing. Choose a random polynomial of degree `t − 1` whose value at 0 is the secret; share `i` is `(i, f(i))`.

Worked example, `t = 2`, mod 97, secret 42, `f(x) = 42 + 13x`: shares `(1, 55)`, `(2, 68)`, `(3, 81)`. From shares 1 and 3, Lagrange interpolation at 0: `55 · 3/2 + 81 · (−1/2) = 42`. One share alone is consistent with every secret. The repo uses the prime `2^521 − 1` and 32-byte secrets ([shamir.py](../dfl/crypto/shamir.py)).

### A.3 Double masking and the never-both rule

Sharing every client's key opens a hole: a server that **wrongly declares a slow client dropped** reconstructs its key, then receives its upload anyway and strips all masks. So each client adds a second, **self mask** from a fresh seed `b_i`, and Shamir-shares both `b_i` and its key `s_sk_i`:

`y_i = x_i + PRG(b_i) + Σ_{j>i} m_ij − Σ_{j<i} m_ij`.

At unmasking the server needs, per client, **one** of two things: for a survivor, shares of `b_j` (its pairwise masks cancel); for a dropout, shares of `s_sk_j` (to strip its pairwise masks from the survivors). **The server must never get both for the same client**, or it reads `x_j`. Honest clients enforce it: [SecAggClient.unmask](../dfl/secagg/protocol.py) refuses if `S` and `D` overlap, if it is not in `S`, or if `|S|` is below the threshold, and a persistent `RevealStore` records, with fsync **before** anything is sent, which share type it revealed for each `(round, peer)` and refuses the other type forever, across restarts and leaders.

### A.4 The four protocol rounds

`U1 ⊇ U2 ⊇ U3` are the clients that finish rounds 0, 1, 2. Survivors `S = U3`, dropouts `D = U2 \ U3`, Shamir threshold `t_sh`.

| Round | Client | Leader | Logged in Raft |
|---|---|---|---|
| 0 AdvertiseKeys | two X25519 key pairs: `c` (encrypt shares), `s` (agree masks); sends public keys | collects them (`U1`), sends the roster | |
| 1 ShareKeys | draws `b_i`; Shamir-splits `s_sk_i` and `b_i`; encrypts share `j` for client `j` (AES-GCM) | relays ciphertexts it cannot read | `KeysCommitted` (`U2`) before delivering |
| 2 MaskedInput | builds `y_i`, uploads it through the normal `SubmitUpdate` | collects; at the deadline fixes `S`, `D` | `SurvivorsCommitted` (`S`, `D`) |
| 3 Unmask | checks the request, records it, reveals `b` shares for `S` and `s_sk` shares for `D` | rebuilds and strips masks, gets `Σ_{j∈S} x_j` | |

Primitives come from the `cryptography` package ([primitives.py](../dfl/crypto/primitives.py)): X25519 key agreement, HKDF-SHA256 to derive per-purpose keys, AES-GCM to carry shares through the untrusted relay, ChaCha20 as the mask generator. Fresh keys and `b` every round.

**Groups and threshold.** The cohort is split into groups of about `secagg.group_size` (0 = one group). A group of `m` has `t_sh = min(m, max(2, ⌈0.667·m⌉))` ([secagg_leader.py `make_groups`](../dfl/coordinator/secagg_leader.py)): for `m = 5`, `t_sh = 4`, so one dropout is tolerated. `K` still applies on top.

### A.5 Why the survivor set goes through Raft before unmasking

The danger is a change of mind across a failover. Leader L1 sees uploads from 1, 2, 4, takes `S = {1,2,4}`, `D = {3}`, and asks for unmasking: clients reveal `b` shares of 1, 2, 4 and `s_sk` shares of 3. L1 crashes. L2, not knowing L1's sets, then receives 3's slow upload and asks for `b` shares of 3. Now the server holds both share types for client 3 and reads `x_3`, though each leader followed the protocol.

The fix: `S` and `D` are committed (`SurvivorsCommitted`) **before the first unmask request** ([secagg_leader.py](../dfl/coordinator/secagg_leader.py), [state.py](../dfl/coordinator/state.py)). After that the state machine refuses any further accept for the group and refuses to change the sets; a new leader reads them from the log and can ask only for what L1 was entitled to, and clients repeat the same reveals. The state machine also refuses `Aggregated` for a SecAgg round that has not committed its survivors, and `Unmask` replies are fenced by term (fix B7). Checkers C7 ("no client revealed both types") and C9 ("unmask only after survivors committed") verify it after every run.

### A.6 Fixed point and client-side weighting

Masks work on integers; updates are floats. The client multiplies by `2^16` (`secagg.scale_bits`), rounds **stochastically** (0.3 becomes 19661 with probability 0.8 and 19660 with 0.2, so it is unbiased), saturates so a group sum cannot wrap, and stores two's complement.

The server cannot multiply a masked update by `n_k`, so the **client pre-scales**: it uploads `w_k · Δ_k` with `w_k = n_k / 65536` (`secagg.weight_ref`) and appends `w_k` as one extra coordinate. The unmasked group sum is `(Σ w_k Δ_k, Σ w_k)`, exactly what a weighted mean needs. The coordinator checks the claimed weight against `n_samples`, which the client also reports, so a lying client can still inflate its weight.

### A.7 SecAgg+: logarithmic instead of linear cost

Classic SecAgg masks every pair in a group, so per-client cost grows linearly with group size `n`. SecAgg+ uses a sparse **Harary graph** `H_{k,n}`: members sit on a ring (in a random order drawn from `(seed, round, group)`) and each is joined to `k/2` neighbours on each side, so everyone has exactly `k` neighbours ([secagg/graph.py](../dfl/secagg/graph.py)).

- **Degree** `k = 2⌈log2 n⌉`, made even, capped at `n − 1` (where it becomes the complete graph, i.e. classic SecAgg). `n = 5 → 4` (complete), `n = 20 → 10`, `n = 80 → 14`, `n = 1000 → 20` instead of 999.
- **Threshold** per neighbourhood (`k` neighbours plus the client): `t = min(k + 1, max(2, ⌈0.5·k⌉ + 1))`. `k = 10 → 6`, `k = 20 → 11`; classic at `n = 40` would need 27.
- **Only the degree is logged.** Leader, successor leaders and clients all recompute the same graph from `(seed, round, group, sorted members, degree)`. A client refuses a neighbour list that differs from its own computation (`check_graph`), so a malicious leader cannot shrink a neighbourhood.
- **Feasibility check before unmasking.** With a sparse graph an unlucky dropout pattern can leave fewer than `t` surviving shares of some secret. Before sending any unmask request the leader checks that every survivor's neighbourhood (itself included) and every dropout's neighbours hold at least `t` survivors; a group that fails is dropped without anyone revealing anything.

The masking arithmetic is unchanged; only the set of pairs shrinks. Switch it on with `secagg.enabled=true secagg.plus.enabled=true`.

### A.8 Limits

Semi-honest only: no signatures on key advertisements, no consistency-check round, so a lying server could show different clients different survivor sets (the Raft commit protects against a *crashing* leader, not a lying one). The server cannot check that a masked input was clipped. Key-exchange state lives in the leader's memory, so a crash during `keys` aborts the round. SecAgg cannot be combined with update compression (masks need dense vectors) and hides who contributed what, not what the sum contains.

---

## Part B. Byzantine robustness

### B.1 Why averaging is fragile

The mean is linear, so one extreme input moves it arbitrarily: `(1.0, 1.2, 0.9, 1.1, 50.0)` has mean 10.84 though four values are near 1.

### B.2 Attacks

All in [attacks.py](../dfl/plugins/attacks.py). Data poisoning changes the training data; model poisoning changes the update.

| Attack | What the attacker does |
|---|---|
| Label flip | trains on `y → 9 − y` |
| Sign flip | sends `−4 · Δ` |
| Backdoor | stamps a 4×4 bright square on half its images, relabels them to class 0, trains, then boosts the update ×3 ("model replacement"). Success is measured by the **attack success rate (ASR)**: the fraction of triggered test images classified as the target |
| ALIE ("a little is enough") | all attackers send the benign `mean − z·std` per coordinate: inside the normal spread, so outlier tests miss it, yet consistently biased. Needs the honest updates' statistics (emulation only) |
| Adaptive backdoor | a backdoor rescaled to the median benign norm, so norm-based screens see nothing |

In emulation the malicious set is drawn once per run; deployed Byzantine clients ([client/node.py](../dfl/client/node.py)) use the same seeded set (or `attack.clients`) and attack from `attack.start_round` on. A chaos scenario's `byzantine` event is compiled into exactly these config keys before the run, so it fires at the same round every time.

### B.3 Defenses

All in [robust.py](../dfl/plugins/aggregators/robust.py); deterministic, sorted by client id, so a new leader recomputes the same bytes.

| Defense | Rule |
|---|---|
| Coordinate-wise median | per coordinate, the median of the inputs |
| Trimmed mean (β) | per coordinate, drop the `⌊β·m⌋` largest and smallest, average the rest |
| Krum / Multi-Krum | score each input by the summed squared distance to its `m − f − 2` nearest others; keep the best one (Krum) or average the best few (Multi-Krum) |
| NormClip | clip each input to a norm bound (default the median norm), then FedAvg |
| FLTrust | the server trains its own update `g0` on a small clean **root set**; each input gets trust `ReLU(cos(g_i, g0))`, is rescaled to `‖g0‖`, and the result is the trust-weighted mean |

Worked example on `(1.0, 1.2, 0.9, 1.1, 50.0)`: median `1.1`; trimmed mean with `β = 0.2` drops `0.9` and `50.0` and gives `1.1`; Krum with `f = 1` scores `1.0` and `1.1` at `0.02` and `50.0` at about 4,773, so it returns `1.0` (tie broken by lower id).

Two honesty flags: Krum's guarantee needs `m > 2f + 2` inputs; the code still runs with fewer but logs `krum_guarantee=false` every round it does not hold. FLTrust assumes the server holds clean data; its 100-sample root set is **carved out of the test set** (and removed from evaluation), so it never overlaps a client shard. FLTrust is emulation only.

### B.4 The conflict with SecAgg, and the group-size dial

A robust rule must compare individual updates; SecAgg exists so the server cannot see them. The resolution: split clients into random groups of size `g`, run SecAgg inside each group, and run the robust rule **across the group means**.

```mermaid
flowchart LR
    subgraph G1["Group 1"]
      a1["x1"] --- a2["x2"]
    end
    subgraph G2["Group 2"]
      b1["x3"] --- b2["x4 (attacker)"]
    end
    G1 -- "SecAgg: one sum" --> M1["mean 1"]
    G2 -- "SecAgg: one sum" --> M2["mean 2 (poisoned)"]
    M1 --> R["robust rule across group means"]
    M2 --> R
```

`g = 1`: full robustness, no privacy. One group of everyone: full privacy, nothing to compare. A group is **poisoned** if it holds at least one attacker. With attacker fraction `f` and random groups:

`P(poisoned group) ≈ 1 − (1 − f)^g`

| f \ g | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| 0.1 | 10% | 19% | 41% | 65% |
| 0.2 | 20% | 36% | 67% | 89% |
| 0.3 | 30% | 51% | 83% | 97% |

(`f = 0.2, g = 5`: `1 − 0.8^5 = 67.2%`. Exactly, for 4 attackers among 20 clients: `1 − C(16,5)/C(20,5) = 71.8%`.) So the robust rule faces a far larger effective attacker fraction than `f`: the median needs under 50% poisoned inputs, trimmed mean at most `β`, and Krum `n_groups > 2·(poisoned groups) + 2`. With few groups the rules also **degenerate**: the median of 4 values is the mean of the middle two, which is exactly what trimmed mean with `β = 0.25` returns, and with 2 groups both are the plain mean. This is the E6 result, predicted rather than surprising.

In emulation `aggregation.group_size` does the reduction; in deployment `secagg.group_size` makes the groups and the leader hands the unmasked group sums to the aggregator. Config validation ([modes.py](../dfl/plugins/modes.py)) rejects combinations that cannot mean what they say: a robust rule with SecAgg needs at least 2 groups; FedBuff refuses robust rules, SecAgg and grouping; compression refuses SecAgg; SecAgg+ requires SecAgg.

---

## Part C. Differential privacy

### C.1 Definition

A randomized mechanism `M` is **(ε, δ)-differentially private** if for any two neighbouring data sets `D`, `D'` (one individual's data differs) and any set of outputs `O`:

`Pr[M(D) ∈ O] ≤ e^ε · Pr[M(D') ∈ O] + δ`.

`ε` bounds how much any outcome's probability may change when one individual joins: `e^0.1 = 1.105` (barely distinguishable), `e^1 = 2.72`, `e^5 = 148` (weak). `δ` is the probability the bound fails; the project reports at `δ = 10⁻⁵`. Here the individual is a whole **client** (client-level DP). A deterministic function cannot be DP: we add calibrated noise.

### C.2 Clipping and the Gaussian mechanism

If one individual can change a vector output by at most `Δ₂` in L2 norm (its **sensitivity**), adding Gaussian noise `N(0, σ²Δ₂²)` per coordinate gives DP; `σ` is the **noise multiplier**. An update has no natural bound, so we **clip**: `Δ_k ← Δ_k · min(1, C / ‖Δ_k‖)`. With `C = 0.4`, an update of norm 2.5 is multiplied by 0.16; one of norm 0.3 is untouched. After clipping, one client changes the sum by at most `C`.

The client pipeline runs in a fixed order: **clip → weight → noise → quantize → mask** ([transforms.py](../dfl/plugins/transforms.py)). Weighting comes after clipping and the DP weight is at most 1, so it can only shrink a contribution and the sensitivity stays `C`. Clipping alone biases the result, so E9 has a clip-only reference.

### C.3 DP-FedAvg and why cohorts must be large

DP-FedAvg (McMahan et al. 2018): sample a cohort of `m`, clip each update to `C`, add `N(0, σ²C²)` to the **sum**, divide by `m`. The noise on the average shrinks as `1/m`.

Worked example, `small_cnn` (`P = 114,314`, `√P = 338`), `C = 0.4`, `σ = 1`. The noise on the average has norm about `σC√P/m`, the signal at most `C = 0.4`:

| m | noise norm on the average | vs signal ≤ 0.4 |
|---|---|---|
| 20 | 6.76 | 17× larger |
| 100 | 1.35 | 3.4× larger |
| 500 | 0.27 | smaller |

That is the quantitative reason DP needs hundreds of clients per round (E9).

### C.4 Central versus distributed noise

| `dp.mode` | Who adds noise | Trust needed |
|---|---|---|
| `central` | the server, once, to the aggregate | the server adds it honestly |
| `distributed` | each client adds `N(0, σ²C²/K)` before masking | none: with SecAgg the server only sees an already-noisy sum |

Independent Gaussians add in variance, so `K` survivors give exactly `σ²C²`. Sizing for the **minimum** participation `K` means dropouts never weaken ε. The catch: if `m > K` clients survive, the variance is `m/K` times larger than needed. In E9 `K = 0.7 × cohort` and normally everyone survives, so distributed runs carry `1/0.7 = 1.43×` the variance (1.2× the standard deviation) of central runs at the same ε. Any central-vs-distributed gap must be read with that factor.

### C.5 Accounting over many rounds

Each round releases one noisy sum; we track the total with **Rényi DP (RDP)**. The Gaussian mechanism at multiplier `σ` costs `α/(2σ²)` at order `α`; `T` rounds cost `T` times that; conversion to `(ε, δ)` is `ε = min_α [RDP(α) + ln(1/δ)/(α − 1)]`. One round at `σ = 1`, `δ = 10⁻⁵`: minimize `α/2 + 11.51/(α − 1)`, minimum near `α = 5.8`, `ε ≈ 5.3` (no subsampling; a hand computation for intuition).

**Subsampling** helps a lot: a client not selected in a round loses nothing that round, so cohorts of 20 out of 1000 (`q = 0.02`) give a far smaller ε than cohorts of 500 at the same `σ` and rounds. The repo asks the Opacus RDP accountant ([accounting.py](../dfl/privacy/accounting.py)) for ε given `(σ, q, steps = committed rounds, δ)`. Caveat: Opacus assumes Poisson sampling; the emulator draws a fixed-size cohort, the usual approximation.

### C.6 Measuring what an attacker gets

**Membership inference (MIA).** Given the final model and a candidate point, was it in training? Models have lower loss on training data, which is the signal.

- **Loss-threshold attack** ([mia.py](../dfl/privacy/mia.py), Yeom et al. 2018): score = negative loss. Quality is the **AUC**, the probability a random member outscores a random non-member (0.5 = coin flip). Example: member losses `(0.1, 0.2, 0.3)`, non-members `(0.25, 0.5, 0.6)`: members win 8 of 9 pairs, AUC 0.89. Measured per sample and per client.
- **Shadow-model attack** ([shadow.py](../dfl/privacy/shadow.py), Shokri et al. 2017): the attacker trains shadow models on data from the same distribution (half the test set), so it knows who was a member of each shadow, and fits a classifier on features of the model's output (top-3 softmax, loss, true-class probability, margin). That classifier is then pointed at every E9 final model. It runs after the grid (it needs the saved final models), on MNIST and CIFAR.

**Gradient inversion** ([inversion.py](../dfl/privacy/inversion.py); Zhu et al. 2019, Geiping et al. 2020). The server starts from random dummy images and optimizes them so their gradient matches the observed update (cosine loss plus a smoothness prior); the label of one image can be read from the last layer's bias gradient. Quality is **PSNR** `= 10·log10(1/MSE)` in dB (MSE 0.01 gives 20 dB; around 20 dB and above a digit is recognisable) and **SSIM** (1 = identical). Scenarios: one image (`plain_b1`), a batch of 4, a clipped and noised update, one client's distributed-DP share, and the SecAgg sum of 20 single-image updates. Caveat: it attacks one SGD step at initialization with labels known, a worst case for the defender.

---

## Common confusions

- **Masks are not encryption.** Masks are added and cancel; AES-GCM only carries shares through the relay.
- **Dropout vs slow.** The server cannot tell them apart in time; double masking plus the never-both rule makes a wrong guess harmless.
- **"The server sees only the sum" is per group.** Group size `g` trades privacy against robustness.
- **ASR is not accuracy.** A backdoored model can have 98.7% clean accuracy and 100% ASR; report both.
- **Clipping is not privacy.** Clipping bounds sensitivity; privacy comes from noise calibrated to that bound.
- **SecAgg is not DP, and MIA AUC 0.5 is not proof.** SecAgg hides individuals from the server; DP limits what the output reveals; a failed attack only says that attack failed.
