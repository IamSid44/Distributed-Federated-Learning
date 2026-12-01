# DEMO_GUIDE: live evaluation runbook

Distributed Federated Learning (Raft-replicated coordinator, SecAgg+, Byzantine robustness, chaos engine,
invariant checkers C1-C10, live dashboard). For the two presenters. Read section 0 first; everything else is
reference. The per-act details behind this guide live in `scripts/demo/README.md`.

Conventions: PowerShell commands run from the repo root on the laptop and use the venv interpreter
(`.\.venv\Scripts\python`). Bash blocks are for the servers. `<IP_A>`, `<IP_B>`, `<RUN>` and `<JOBID>` are
placeholders you fill in. Secrets (W&B and Hugging Face keys) live in the gitignored `.env`; never open it on
screen.

---

## 0. Cheat sheet

### 0.1 The 10-minute plan (Tier C: one laptop, offline, default)

| Time | Segment | How | Budget | If it breaks |
|---|---|---|---|---|
| 0:00 | Thesis and architecture | Show `figures\diagrams\arch_macro.png` (`Invoke-Item`) | 0:45 | skip the picture, talk |
| 0:45 | Act 2: kill the leader in every phase | **live** | 2:45 | `replay act2` |
| 3:30 | Act 3: SecAgg+ dropout and leader kill | **live** (opener `figures\e9_inversion.png`) | 2:45 | `replay act3` |
| 6:15 | Act 4: Byzantine clients vs group size | **replay** of the deployed backup (live takes 4-6 min) | 1:45 | none needed, it is already a replay |
| 8:00 | Act 5: mixed chaos on 3 hosts | **replay at speed 5** (live takes about 3 min) | 1:30 | `report.txt` is printed first |
| 9:30 | Close: invariants held, headline numbers (section 7.2) | talk | 0:30 | |

Longer slots: add Act 1 live (1.5 min, bit-identical models), run Act 5 live, replay Act 6 (FedLoRA). If the
evaluator wants "real machines", swap Act 5 for the two-laptop LAN run (section 4); start the agents before
the talk so only the `drive` command is live.

Say "this is a recording" every time you replay.

### 0.2 The 5 commands to know

```powershell
.\.venv\Scripts\python scripts\demo\demo.py act2                       # run an act live (act1 .. act5; act4 --deployed; act6)
.\.venv\Scripts\python scripts\demo\demo.py replay act3 --speed 5      # the recorded backup into the dashboard
.\.venv\Scripts\python scripts\demo\demo.py prepare                    # (re)create the checkpoint the acts start from, ~40 s
.\.venv\Scripts\python -m dfl.checkers.post runs\<RUN>                 # the invariant checkers on any run directory
.\.venv\Scripts\python -m dfl.obs.dashboard --replay runs\<RUN> --speed 5   # dashboard for any finished run
```

Exit codes of `demo.py`: 0 green, 1 red (a checker failed), 2 the run did not start or finish. Ctrl+C stops
everything the act started (processes, agents, dashboard).

### 0.3 If X fails, do Y

| Symptom | Do |
|---|---|
| Act ends with a red `NOT GREEN: <names>` banner | Say it is a real result. Point at the red row in the printed table, then `replay actN`. Do not rerun and hope. |
| Act does not start (exit 2, "no run directory reported") | Look at the log path it printed (`runs\_demo\actN\*.log`). Do not debug live: `replay actN`. |
| Browser did not open or shows a blank page | Use the URL printed by the script (`dashboard: http://127.0.0.1:<port>/`; the port can be 8081+ if 8080 was busy). Ctrl+F5. |
| Dashboard connected but empty | Run was started without the push address. Use the script's own launch (it sets `DFL_OBS_ADDR`), or replay. |
| Laptop stalls or fans scream | Ctrl+C once, wait 10 s, `replay actN`. Never run two acts at once. |
| Port already in use | The script searches upward for a free port; use the printed URL. For leftovers see section 8. |
| Replay crashes at import | You used the system Python 3.10. Use `.\.venv\Scripts\python`. |
| LAN: agent cannot reach peer | Section 4.1 and 4.5 (firewall, network profile, IP), table in section 8. If not fixed in 2 minutes, fall back to Tier C act 5. |
| Cluster job pending or failed | Show the finished run you prepared earlier (section 5.4) or replay act 5. |
| Evaluator asks something you do not know | "That is in the report, section X" (section 7.1) or "not implemented, see limitations" (section 7.3). Do not improvise numbers. |

---

## 1. T-60 minutes checklist

Do these in this order; tick each.

1. **Power and performance.** Both laptops on mains. Windows power mode "Best performance". Rounds are CPU bound
   and a 5-client act starts up to 9 processes plus the dashboard.
2. **Close everything else:** other Python processes, Docker, IDE indexers, video calls, OneDrive sync (pause it),
   browsers except one window. Antivirus real-time scan on the repo folder is a common cause of slow starts.
3. **Network (only for Tiers A and B).** Phone hotspot or a cable is more reliable than campus Wi-Fi, which often
   isolates clients from each other. Tier C needs no network.
4. **Venv sanity** (must print `ok`):
   ```powershell
   .\.venv\Scripts\python -c "import dfl, torch, grpc, fastapi, uvicorn; print('ok', torch.__version__)"
   ```
   Protobuf stubs missing (ImportError on `dfl.proto`)? `.\.venv\Scripts\python scripts\gen_proto.py`.
5. **Smoke test** (about 40 s, starts a real 3-replica deployment; do not run it while anything else heavy runs):
   ```powershell
   .\.venv\Scripts\python -m pytest -q tests\test_deploy_smoke.py
   ```
   Expect `1 passed`.
6. **Checkpoint present** (all acts start from it; accuracy is meaningful from round 1):
   ```powershell
   Test-Path datasets\checkpoints\demo_small_cnn.safetensors     # must say True
   .\.venv\Scripts\python scripts\demo\demo.py prepare            # only if False; about 40 s, expect accuracy about 0.98
   ```
7. **Backups present and green:**
   ```powershell
   Get-ChildItem runs\_demo\backup -Recurse -Filter backup.json | ForEach-Object { Get-Content $_.FullName -Raw | ConvertFrom-Json | Select-Object act, ok, recorded }
   ```
   You want acts 1 to 6, `ok = True`. Acts 1-5 were re-recorded on the current code; the act 6 backup is from
   19 Nov (earlier code, say so if asked). Replay one at high speed to prove the dashboard works:
   ```powershell
   .\.venv\Scripts\python scripts\demo\demo.py replay act2 --speed 20
   ```
   Close with Ctrl+C. After any code change, re-record: `.\.venv\Scripts\python scripts\demo\demo.py record act2`.
8. **Free ports 8080 and 7900** (check with `netstat -ano | findstr ":8080 :7900"`; empty is good).
9. **Screen.** Mirror or extend the display, set the browser zoom to 110-125 % (Ctrl +), and press the
   dashboard's **Theme** button until it reads well on the projector (auto, light, dark). Terminal font size up
   (Ctrl + scroll). Put the terminal left and the browser right, or the reverse, and keep the same layout all demo.
10. **Notifications off** (Focus assist), no pop-ups over the dashboard. Do not show `.env`.
11. **One dry act** if time allows: `.\.venv\Scripts\python scripts\demo\demo.py act2 --rounds 3 --clients 4 --no-pause --no-browser --hold 1`
    (about 1 min). Then clean up (section 8 "stale state").
12. **Open in tabs/windows, ready to alt-tab:** `figures\diagrams\arch_macro.png`, `figures\e9_inversion.png`,
    `report\main.pdf`, the W&B project page (section 7.1).

Tier B extras (two laptops): firewall rule, same commit on both, datasets copied, IPs noted (section 4.1-4.2).
Tier A extras: `ssh dfl-rce` works, a finished cluster run is on disk (section 5).

---

## 2. What the demo shows (30 seconds of context for the audience)

One federated training run is 3 Raft coordinator replicas (the control plane; its log holds only metadata and
hashes, about 3.1 kB per round), 2 blob nodes (content-addressed SHA-256 store for the tensors, about 30 MB per
round on the CIFAR integration run) and N client processes, all talking gRPC, every link going through our chaos
proxy. Claim: whatever we break (leader, links, clients), the invariants C1-C10 still hold and training continues.
Every act ends with the same two things: the post-run checker table and one banner.

Banner and table to read out, every time:

```
  C1   PASS  * 4 terms, one leader each
  C2   PASS  * 30 accepted updates in committed rounds, each once
  ...
  rounds pass  * 6 of 6 rounds committed (none lost)
##############################################################################
  Act 2: ALL CHECKERS GREEN
```

`*` marks the checks required for that act; `n/a` means "not applicable to this run" (for example C7 without
SecAgg), not failure; on the dashboard `inconclusive` means "not enough events yet".

| Act | Required green | Mode | Laptop run time |
|---|---|---|---|
| 1 | C1-C6, same final model hash | emulation, then 3 replicas | about 1.5 min |
| 2 | C1, C2, C4, no round lost | 3 replicas | about 1 min |
| 3 | C1, C2, C3, C4, C7, C9 | 3 replicas, SecAgg+ | about 2 min |
| 4 `--deployed` | C1, C2, C4, grouped median cuts ASR | 3 replicas, 2 runs | about 4-6 min |
| 5 | C1, C2, C4, C5, C6 | 3 replicas on 3 loopback hosts | about 3 min |
| 6 | C1, C2, C4 | 3 replicas, FedLoRA (GPU) | about 3-5 min + model load |

---

## 3. Tier C: single laptop, offline (default)

General rules:

* Run from the repo root. Each act starts the dashboard, opens the browser, **pauses at talking points**
  (press ENTER to continue; the prompt text is a hint of what to say), runs, prints the checkers and the banner,
  then waits at "dashboard still live; ENTER to close it". `--no-pause` removes all prompts; `--hold N` keeps the
  dashboard N seconds after the verdict instead of waiting.
* Defaults on the laptop profile (rounds, clients): act 1: 5/5, act 2: 6/5, act 3: 5/6, act 5: 8/6,
  act 4 deployed: 8/10, act 6: 2/4. Override with `--rounds N --clients N`.
* Put `--extra key=value ...` **last** on the command line (it swallows every following token).
* `.ps1` wrappers exist (`.\scripts\demo\act2_leader_kill.ps1`); they only pick the venv Python. Use whichever
  you rehearsed.

### 3.1 Act 1: emulation equals deployment

* **Purpose:** the in-process reference and the real multi-process deployment end at the same model, bit for bit.
* **Command:**
  ```powershell
  .\.venv\Scripts\python scripts\demo\demo.py act1
  ```
* **Audience sees:** first emulation log lines in the terminal, then the dashboard filling: 3 coordinator tiles,
  one leader, accuracy rising per round, no faults.
* **Say:**
  1. "Same config and seed run twice: once in-process (the reference), once as 3 Raft replicas, 2 blob nodes and
     the clients as separate OS processes over gRPC, every link through a chaos proxy."
  2. "Aggregation uses fixed-point integers and batch order is a function of (seed, client, round), so the two
     must be bit-identical, not just close."
  3. "That is checker C3 (recompute every committed round from the logged inputs) and the hash row."
  4. If asked: bit-identity needs the same hardware and the same intra-op thread count. Deployed clients call
     `torch.set_num_threads(cpu // (n+1))` and the script sets `OMP_NUM_THREADS` to match for the emulation. With a
     different thread count the last bits differ (we saw 16 threads mismatch, 3 threads match). Full-size result:
     `figures\e0_summary.csv`.
* **Success:** `hash pass` (two identical sha256 lines), C1-C6 pass, `Act 1: ALL CHECKERS GREEN`. C7-C9 are `n/a`.
* **Duration:** about 1.5 min. **Fallback:** `replay act1 --speed 5`.

### 3.2 Act 2: kill the leader in every phase

* **Purpose:** leader failures at exact protocol points lose no round and violate no invariant.
* **Command:**
  ```powershell
  .\.venv\Scripts\python scripts\demo\demo.py act2
  ```
  Scenario `experiments\chaos\demo_leader_phases.yaml`: failpoint `after_open` in round 1 (leader exits right
  after opening the round), an external hard kill at the opening of round 2, failpoint `collecting` in round 3
  (some updates already in), `after_committed` in round 5. The agent restarts the dead replica from disk after 3 s.
* **Audience sees:** a leader tile turns red, the **Raft term** tile increments, another replica becomes leader,
  the timeline shows the round continuing in the same phase, red bands mark each injected fault, the leader and
  elections tiles change, L-recovery counts "faults, recovered". The terminal then prints the story:
  ```
  r1 became LEADER of term 2 ...   r1 took over round 1 in phase collecting (0 updates already accepted)
  CHAOS kill leader -> coord_r1 (while round 2 is open)
  r2 took over round 3 in phase collecting (2 updates already accepted)
  ```
* **Say:**
  1. **Raft election.** "The coordinator state (round, phase, accepted updates, model hash) is a replicated log.
     Followers time out, a candidate wins a majority, the term goes up. Measured: new leader in 1.1-1.7 s, next
     commit 1.7-6.2 s later (E5)."
  2. **Fencing token (term, round_id).** "Every client call carries the term it believes in. An old leader's
     in-flight work or a stale client is rejected with `REJECTED_STALE_TERM`; clients re-join the new leader.
     That is why C1 (one leader per term) and C5 (no late or stale-term upload accepted) hold."
  3. **Idempotent submits.** "An upload is identified by (round, client). A client that retries after the failover
     is counted once: C2."
  4. **Failpoints.** "We do not hope the kill lands at a bad moment: there are 8 named failpoints (`before_open`,
     `after_open`, `keys`, `collecting`, `after_deadline`, `unmasking`, `after_aggregated`, `after_committed`).
     The leader exits itself at that exact point. The new leader reads the log and resumes: 'took over round N in
     phase collecting with k updates already accepted'."
  5. "The leader dies, but the model never forks: C4, every replica that applied round r has the same model hash."
* **Success:** C1 `N terms, one leader each`, C2 `every accepted update counted once`, C4
  `3 replicas agree on N committed model hashes`, `N of N rounds committed (none lost)`, banner green.
* **Duration:** about 1 min run plus start and stop. **Fallback:** `replay act2 --speed 5`.

### 3.3 Act 3: SecAgg+ with a dropout and a leader kill during unmasking

* **Purpose:** the server only ever sees sums, and that still works when a client dies mid-protocol and the
  leader dies mid-unmasking.
* **Command:**
  ```powershell
  .\.venv\Scripts\python scripts\demo\demo.py act3
  ```
  First open the opener (the script prints its path and pauses): `Invoke-Item figures\e9_inversion.png`.
  Config `experiments\demo\secagg.yaml` (SecAgg+ on; client index 2 exits after sending its key shares in round
  1); scenario `demo_secagg_failover.yaml` (failpoint `unmasking` in round 1, `keys` in round 3, needs >= 4 rounds).
  Add `--secagg-tests` to finish with the SecAgg unit tests (that is the evidence for C8).
* **Audience sees:** a client event `c002 crash_after_share`, a short leaderless gap, the new leader taking over
  round 1 in phase `survivors_committed`, the round committing with the surviving clients, L-C7 and L-C9 green on
  the checker board.
* **Say:**
  1. **Why.** Opener: "A plain FedSGD update inverts back to the training digit, a DP-noised one to noise, and
     even a SecAgg sum leaks at one SGD step from init (E9). So the server must only see sums."
  2. **Masks.** "Each client adds pairwise masks (mod 2^32 on fixed-point values) that cancel in the sum. SecAgg+
     restricts each client to a few neighbours (Harary graph), so per-client cost grows logarithmically (E7)."
  3. **Shamir shares.** "Keys are secret-shared among peers. When a client drops after sharing keys, its pairwise
     masks no longer cancel, so survivors reveal their shares of the dropped client's key and the leader rebuilds
     the masks. For clients that stay, survivors reveal shares of their self mask."
  4. **Survivor set committed before unmasking (C9).** "The survivor set goes through Raft first. Only then is
     any unmask request sent. If the leader dies right after sending the requests (our failpoint `unmasking`), the
     new leader must ask again from committed state, never from its memory."
  5. **Never both share types for one peer (C7).** "If a client revealed both for the same peer, the server could
     unmask that peer's update. Clients refuse; the checker verifies from the logs." (`reveal_refused` does not
     occur here because the committed-state logic never asks twice; unit tests and `RevealStore` cover it.)
  6. **C3.** "The masked sum is still right: each committed round is recomputed bit-exactly (new model =
     base + lr * result)." C8 (masked sum = plain sum) is `n/a` in a deployment because plain inputs are never
     logged; that is the point.
* **Success:** C1, C2, C3, C4, C7, C9 pass (`C7: N reveals, never both types; 0 refusals`, `C9: unmask requests all
  after their survivor sets committed`), all rounds committed, banner green.
* **Duration:** about 2 min. **Fallback:** `replay act3 --speed 5`.

### 3.4 Act 4: Byzantine clients versus group size

* **Purpose:** privacy and robustness trade off through the SecAgg group size g.
* **Command (deployed, the one to show; replay in the 10-minute plan):**
  ```powershell
  .\.venv\Scripts\python scripts\demo\demo.py replay act4 --speed 5
  .\.venv\Scripts\python scripts\demo\demo.py act4 --deployed      # live: 2 deployments, 4-6 min
  .\.venv\Scripts\python scripts\demo\demo.py act4                 # emulation, table only, 2-4 min
  ```
  Config `experiments\demo\byz_deploy.yaml` (10 clients, Dirichlet 0.5, K = 5, 8 rounds, from the checkpoint),
  scenario `demo_byzantine.yaml`: 20 % of the clients (a seeded pick) plant a backdoor trigger from round 2, boosted
  x3. Run 1 is FedAvg; run 2 is the coordinate **median across SecAgg groups of size 2** (5 groups).
  The replay prints the saved report (both final ASRs) and shows the dashboard of the **second** (median) run;
  the FedAvg run is in the report text.
* **Audience sees (live):** the attacker chips marked on the cluster grid, a purple dashed **ASR** line and a
  marker at round 2. FedAvg: ASR climbs to near 100 % while clean accuracy holds. Median over groups: ASR stays low.
* **Say:**
  1. "The backdoor keeps clean accuracy high, so accuracy alone does not show the attack. ASR is the share of
     triggered test images classified as the attacker's target."
  2. "SecAgg means the server sees only group sums. A robust rule (median, trimmed mean, Krum) therefore runs
     across groups. A group is poisoned if it contains at least one attacker: probability 1 - (1 - f)^g
     (f = 0.2: 20 % at g = 1, 67 % at g = 5)."
  3. "Bigger groups: stronger privacy, less robustness. E6 measured it within 2 points: FedAvg ASR 99.98 %,
     median g = 1 1.5 %, median g = 5 99.9 % (20 rounds, 3 seeds)."
  4. Honest scope: "On CIFAR-10 only Krum and Multi-Krum stop the backdoor (ASR 4-6 % vs 98 % undefended, E8); MNIST
     results do not transfer."
* **Success:** row `asr: grouped median cuts ASR: X% (FedAvg) -> Y%`, C1, C2, C4 pass, banner green. The emulated
  variant ends with `ASR FLIPS AS PREDICTED`; short runs (< 10 rounds) may not reproduce it, keep the defaults.
  Checkers C1-C9 do not apply to the emulated variant (no cluster).
* **Fallback:** the replay is the fallback; if it fails show `figures\e6_group_size.png` and the report table.

### 3.5 Act 5: mixed chaos on three loopback hosts

* **Purpose:** everything at once (slow links, partition, crash, freeze), safety never violated, progress resumes.
* **Command:**
  ```powershell
  .\.venv\Scripts\python scripts\demo\demo.py act5
  .\.venv\Scripts\python scripts\demo\demo.py replay act5 --speed 5     # the 10-minute-plan version
  ```
  `--hosts 3` puts roles on 127.0.0.1, .2 and .3 with one agent each, so a partition isolates a whole node in both
  directions. Scenario `demo_mixed.yaml`: baseline 5 ms delay on every link; round 1 slow lossy client uplinks
  (120 ms, 20 Mbit/s, 0.5 % loss, 25 s); round 2 leader's node blackholed 8 s; round 3 random client killed and
  restarted after 5 s; round 4 follower frozen 6 s; round 6 leader partition with RST 5 s; round 7 heal.
* **Audience sees:** the red chaos bands filling the timeline, a term bump after the partition, a client tile
  flashing, round times stretching, the aborted counter maybe nonzero (a round that missed its deadline is
  retried), the Communication panel showing bytes keep flowing.
* **Say:**
  1. **Chaos proxy.** "Every cross-process link goes through a userspace TCP proxy that can add delay, jitter,
     bandwidth limits, loss, blackhole (silence) or reject (RST). No root, no tc; same code on laptop, LAN and
     SLURM."
  2. **Partitions.** "The leader's node is cut off. The majority side elects a new leader and keeps committing;
     the old leader cannot commit without a majority. It cannot be two leaders in one term (C1) and its stale
     uploads are rejected (C5)."
  3. **Safety vs liveness.** "C1, C2, C4, C5, C6 are safety: they may never be violated, even mid-fault. Progress
     is liveness: it can stall during a partition, which is why the dashboard has monitors L-leaderless,
     L-commit-gap, L-abort-rate and L-recovery. Safety green with liveness degraded is the expected honest outcome."
  4. "A round only commits with at least K contributing inputs (C6); stragglers and crashed clients cost a round
     time, not correctness."
* **Success:** C1, C2, C4, C5, C6 pass, `N of N rounds committed`, banner green. `L-recovery` can show
  `inconclusive` if the run ends while the last fault is still active; with the default 8 rounds the heal at round 7
  clears it.
* **Duration:** about 3 min (the partition dominates). **Fallback:** `replay act5 --speed 5`.

### 3.6 Act 6 (optional): federated LoRA on a small LLM

* **Purpose:** the same control plane carries something very different: LoRA adapters of Qwen2.5-0.5B.
* **Command:** laptop GPU here is an RTX 3050 4 GB; prefer the replay, or run it on the GPU server (section 4.8).
  ```powershell
  .\.venv\Scripts\python scripts\demo\demo.py replay act6 --speed 5
  .\.venv\Scripts\python scripts\demo\demo.py act6 --smoke      # offline tiny random model, CPU; prompts are then noise
  ```
* **Say:** "Clients ship adapters (about 1.6 MB per round) instead of the model (2 GB); coordinators never load
  the LLM; one GPU is shared by the clients under a file lock; FFA-LoRA. E10 at larger scale: 1/84 of full
  fine-tuning's upload bytes, perplexity 4-5 % below the base model."
* **Success:** C1, C2, C4 pass; the base-model vs federated-adapter answers are printed after the run.

---

## 4. Tier B: two laptops on a LAN, and the GPU server

Use this to show real network separation. Everything runs the same plan, agents and chaos proxies as the
cluster. Machine A runs blob2, coordinator r0 and r2, clients 0, 2, 4 and the dashboard; machine B runs blob1,
coordinator r1 and clients 1, 3.

### 4.1 Prerequisites (do at T-60, both laptops)

* Same commit checked out on both (`git rev-parse --short HEAD` equal), `.venv` built on both:
  ```powershell
  .\.venv\Scripts\python -m pip install -e ".[dev,dash]"
  .\.venv\Scripts\python scripts\gen_proto.py
  ```
* `datasets\mnist.pt` present on both (it is not in git; copy the file). Because the plan starts from the demo
  checkpoint, also copy `datasets\checkpoints\demo_small_cnn.safetensors` to the same relative path on B (every
  coordinator loads it; agents run from the repo root, so a relative path works).
* **Activate the venv in every terminal that starts an agent or driver.** Plans call plain `python`:
  ```powershell
  Set-ExecutionPolicy -Scope Process Bypass
  .\.venv\Scripts\Activate.ps1
  python -c "import dfl; print('ok')"
  ```
* Both laptops on the same network, profile "Private" (a "Public" profile blocks inbound):
  ```powershell
  Get-NetConnectionProfile                                    # NetworkCategory must be Private
  Set-NetConnectionProfile -InterfaceAlias "Wi-Fi" -NetworkCategory Private     # admin; use your alias
  ```
* **Firewall, admin PowerShell, on both laptops** (ports base..base+99 = 21000-21099, inbound TCP):
  ```powershell
  New-NetFirewallRule -DisplayName "DFL" -Direction Inbound -Protocol TCP -LocalPort 21000-21099 -Action Allow -Profile Private
  ```
* **Find the IPs:** `ipconfig` and read the IPv4 of the Wi-Fi or Ethernet adapter. Call them `<IP_A>` and `<IP_B>`.
  Check the clocks agree within a second (`w32tm /resync`); the post-run C5 check allows 50 ms skew.

### 4.2 Port layout (per machine, base 21000)

| Port | Use |
|---|---|
| base+0..2 | coordinator client ports (r0, r1, r2) |
| base+3..5 | Raft ports |
| base+6..7 | blob nodes |
| base+8 (21008) | dashboard ingest (every process pushes events here, machine A) |
| base+9 (21009) | dashboard web page, machine A: `http://<IP_A>:21009/` |
| base+10 (21010) | node agent (control port) |
| base+20.. | chaos-proxy links |

### 4.3 Step 1: write the plan (machine A)

```powershell
python -m dfl.deploy.lan plan --config experiments/demo/plain.yaml --hosts <IP_A> <IP_B> `
    --scenario experiments/chaos/demo_mixed.yaml --out runs/_plans/lan_demo.json `
    rounds=8 init.model_path=datasets/checkpoints/demo_small_cnn.safetensors
```

It prints the per-machine commands (the list below is the same) and a JSON line with the `run_id`. Hosts order
matters: the first host is A (it also drives and serves the dashboard). `--port-base` changes 21000;
`--no-live-dashboard` disables the event-push dashboard. Scenario `demo_mixed.yaml` has events up to round 7, so
use `rounds=8`. If you have not rehearsed chaos on the two laptops, use `experiments/chaos/demo_leader_phases.yaml`
(simpler, one leader-kill story). Copy `runs\_plans\lan_demo.json` to the **same relative path** on B (USB, shared
folder, `scp`, or `Copy-Item \\<IP_B>\c$\...`).

### 4.4 Step 2: prepare data and start agents (both machines)

```powershell
python -m dfl.deploy.lan prepare --plan runs/_plans/lan_demo.json
python -m dfl.deploy.agent --plan runs/_plans/lan_demo.json --host <OWN_IP>
```

Start the agent on A (its terminal then stays busy), then on B. A Windows Defender dialog may pop up the first
time: tick **Private** and Allow (if you missed it, run the firewall command of section 4.1). Agents exit when the run is shut down, so **start
fresh agents before every run**.

### 4.5 Step 3: verify connectivity (before you drive)

```powershell
Test-NetConnection <IP_B> -Port 21010        # from A: TcpTestSucceeded : True means B's agent is reachable
Test-NetConnection <IP_A> -Port 21010        # from B
python -m dfl.chaos.control --plan runs/_plans/lan_demo.json status      # from A, lists every agent and process
```

### 4.6 Step 4: drive the run and show the dashboard (machine A, second terminal, venv active)

```powershell
python -m dfl.deploy.slurm drive --plan runs/_plans/lan_demo.json --scenario experiments/chaos/demo_mixed.yaml --timeout 7200
```

(`drive` is not SLURM-specific: it waits for the agents, plays the scenario, waits for the coordinators, heals and
shuts the agents down. Default timeout 7200 s; for the stage use `--timeout 900`.) Open `http://<IP_A>:21009/` on
A (the dashboard was started by A's agent; nothing to start manually). Talking points are those of acts 2 and 5,
plus: "now the Raft replicas really are on different machines; the partition is real packets dropped by the
proxy on the dialing node." If the agent control port does not answer: check the firewall, the network profile
and that both agents were started with `--host <own IP>` (not 127.0.0.1).

### 4.7 Step 5: collect, merge, check

On **each** machine:
```powershell
python -m dfl.deploy.collect push --plan runs/_plans/lan_demo.json --host <OWN_IP>
```
Get the run id: `python -c "import json; print(json.load(open('runs/_plans/lan_demo.json'))['run_id'])"`.
Copy `runs\<RUN>\procs\<IP_B>\` from B to the same place on A (USB, shared folder, `scp`). Then on A:
```powershell
python -m dfl.deploy.collect merge --plan runs/_plans/lan_demo.json
python -m dfl.checkers.post runs/<RUN> --skew-ms 50
```
Expect C1-C6 pass (C7-C9 `n/a` without SecAgg). Present as: "two real machines, merged logs, the same checkers".
To replay it later: `python -m dfl.obs.dashboard --replay runs\<RUN> --speed 5`.

### 4.8 GPU server (Act 6 live, if a laptop GPU is too small)

`dfl-gpu` (2 x RTX PRO 6000 Blackwell, one MIG-split, shared: other users' jobs are present, so look first).
```bash
ssh dfl-gpu
nvidia-smi                                              # pick a GPU that is not busy; do not kill other users' jobs
cd /scratch/shlok/Temp/Distributed-Federated-Learning
HF_HOME=/data/hf_cache ../.venv/bin/python scripts/demo/demo.py act6 --no-pause --no-browser --hold 120
```
Model and domains must be cached once (needs internet, usually already done):
`HF_HOME=/data/hf_cache ../.venv/bin/python -m dfl.fedlora.run_flat --config experiments/e10/deploy.yaml --prefetch`.
The demo's dashboard listens on 127.0.0.1 of the server; to watch it live, open a second terminal on the laptop
`ssh -L 8080:127.0.0.1:8080 dfl-gpu` and browse `http://127.0.0.1:8080/` (use `--dash-port` if 8080 is taken
there). Otherwise just read the printed table. With `CUDA_VISIBLE_DEVICES=<n>` in front you pin one GPU.
If anything is off, use `replay act6` on the laptop.

---

## 5. Tier A: the RCE SLURM cluster

Real multi-node deployment (8 nodes node01-node08, partition `debug`, no root, no Docker). Use it to prove the
system scales out and to show the finished run; do not make the evaluation depend on queue time.

### 5.1 Prerequisites

```bash
ssh dfl-rce
cd ~/team23-dfl/repo && source ../.venv/bin/activate
python -c "import dfl, torch, grpc; print('ok')"
ls datasets/mnist.pt datasets/checkpoints/demo_small_cnn.safetensors     # both must exist (scp them if not)
mkdir -p runs/_slurm runs/_plans      # SLURM fails instantly (no log) if its --output directory is missing
sinfo -p debug                                                           # nodes idle?
```
Validated on 1 Dec 2026 with exactly the commands below: job 145507, 3 nodes, `demo_mixed` chaos, 8 rounds in
1 min 20 s, 6 leader terms, every checker green. That run is saved for replay in
`runs/_demo/backup/cluster/20261201-140417_demo_deploy_dc6c7097` (use it if the queue is busy).
Shell scripts must have LF line endings (`.gitattributes` enforces it; `sbatch` rejects CRLF).
From the laptop, if the checkpoint is missing on the cluster:
`scp datasets\checkpoints\demo_small_cnn.safetensors dfl-rce:team23-dfl/repo/datasets/checkpoints/`.

### 5.2 Submit

```bash
cd ~/team23-dfl/repo && source ../.venv/bin/activate
PY=$HOME/team23-dfl/.venv/bin/python \
CONFIG=experiments/demo/plain.yaml SCENARIO=experiments/chaos/demo_mixed.yaml \
OVERRIDES="rounds=8 init.model_path=datasets/checkpoints/demo_small_cnn.safetensors" \
sbatch --nodes=3 --partition=debug scripts/slurm/deploy.sbatch
```

Environment variables the script reads: `CONFIG`, `SCENARIO` (`none` disables chaos), `OVERRIDES` (space separated
`key=value`), `REPLICAS` (3), `TIMEOUT` (7200 s), `SKEW_MS` (50), `RESTART_AFTER` (3), `PRUNE_BLOBS` (1 keeps only the
final model), and **`PY`**: the script's default is `<repo>/.venv/bin/python`, but our venv is `~/team23-dfl/.venv`
(next to the repo), so pass `PY=` as above unless `repo/.venv` is a symlink. `--nodes=3` works (roles wrap around);
with 5 or more nodes each coordinator and blob node gets its own machine. The header asks for 8 CPUs and 16 GB
per node and 4 h; add `--cpus-per-task=4 --mem=8G --time=00:30:00` if `debug` limits you.

### 5.3 Watch

```bash
squeue -u $USER                                          # R = running; the job id is <JOBID>
tail -f runs/_slurm/deploy-<JOBID>.out                   # prepare, agents, drive, collect, checkers
tail -f runs/_slurm/agents-<JOBID>.log
python -m dfl.chaos.control --plan runs/_plans/<JOBID>.json status
```
Ports in SLURM: base = 20000 + (JOBID % 400) * 100; compute nodes are not routable from the laptops. The log
prints `run dir: runs/<RUN>`, and ends with `drive exit 0, checkers exit 0, run dir ...` when green (the job's own
exit code is 0 only when both are 0). The checker table is in the same log; re-run it any time:
`python -m dfl.checkers.post runs/<RUN> --skew-ms 50`.

### 5.4 Showing it on the dashboard

The sbatch does not start a live dashboard. Recommended: replay the finished run locally.
```powershell
scp -r dfl-rce:team23-dfl/repo/runs/<RUN> runs\
.\.venv\Scripts\python -m dfl.obs.dashboard --replay runs\<RUN> --speed 5 --replicas 3
```
Open `http://127.0.0.1:8080/` (default `--listen` is `0.0.0.0:8080`). Do this at T-60 with a finished run so
the demo does not wait for the queue. Optional and **untested**: a polling dashboard on the login node, tunnelled:
```bash
# on dfl-rce (login node), while the job runs
python -m dfl.obs.dashboard --plan runs/_plans/<JOBID>.json --listen 127.0.0.1:8080
```
```powershell
ssh -L 8080:127.0.0.1:8080 dfl-rce      # laptop; then browse http://127.0.0.1:8080/
```
This needs the login node to reach the compute nodes' coordinator ports and shows polled status, not pushed events.

### 5.5 What to say

"Same plan, agents and chaos proxies as on the laptop; one agent per SLURM node; coordinators on different
nodes; the chaos engine runs in the driver on the first node. The 200-round CIFAR-10 SecAgg+ integration run
(24 leader terms, 3,995 updates counted once, 200 aggregates recomputed bit for bit) used exactly this script."

---

## 6. Explaining the dashboard panel by panel

Live view: `python -m dfl.obs.dashboard --listen 127.0.0.1:8080 --ingest 127.0.0.1:7900`; a run started with
`DFL_OBS_ADDR=127.0.0.1:7900` streams into it (the acts do this for you). Replay:
`--replay runs\<RUN> --speed 5`. Header: run id, clock, connection pill (`connecting` / live), Theme button.

| Panel | What it shows | What it evidences |
|---|---|---|
| Tiles | Round, committed / aborted, accuracy, Traffic total, leader, Raft term, commit index, elections, faults injected, events. In attack runs also **Backdoor ASR**. | Term and elections move on every failover; committed count versus rounds is "no round lost". |
| Cluster grid | One tile per coordinator, blob node, agent and client with role and term; the leader highlighted; killed processes red; malicious clients carry a purple mark once the attack round is reached. | Which node is leader, who is down, who is the attacker (act 4). |
| Round timeline | Per round, the phases `keys`, `collecting`, `survivors`, `aggregated`, `committed`, `aborted`; **red bands** are injected faults. | The round state machine as committed in the log; a fault overlapping a round that still commits shows recovery. Phases `keys` and `survivors` only exist with SecAgg. |
| Accuracy | Accuracy versus round and versus wall time; the dashed purple ASR line plus a marker at the attack's first round. | Training continues through faults; backdoor success (act 4). |
| Communication | Per-round uplink, downlink and control bytes; cumulative traffic; the header gives control traffic as a share of data (about 0.2 %). | Raft carries hashes and decisions, tensors go to the blob store (diagram `raft_log_vs_blob`): replication is cheap. |
| Test loss | Test loss per round. | Convergence; useful when accuracy saturates. |
| Submissions | Counts of accepted, late, stale term, duplicate and conflict uploads. | C2 and C5 in action: duplicates and stale-term uploads exist, and are rejected, never counted. |
| Checkers | Live L-C1, L-C2, L-C4, L-C5, L-C6, L-C7, L-C9 and the liveness monitors L-leaderless, L-commit-gap, L-abort-rate, L-recovery. Green pass, red fail (stays red), amber `inconclusive` (not enough events yet), grey `n/a`. Hover for the detail text. | The invariants, evaluated online. The post-run table is the authoritative version computed from the logs. |
| Recent events | Event stream with a filter per stream. | Concrete story: `became_leader`, `resume_round`, failpoint exits. |

Mapping to checkers: C1 one leader per term; C2 each update counted once in its round; C3 aggregate recomputed
bit-exactly from logged inputs; C4 replicas have the same committed model hashes; C5 no late or stale-term accept;
C6 a commit needs at least K inputs; C7 never both share types for one peer; C8 masked sum = plain sum (unit tests,
`n/a` in deployments); C9 unmask only after the survivor set is committed; C10 same config and seed give the same
final hash (across runs given to the checker).

---

## 7. Q&A ammunition

### 7.1 Where results live

| What | Where |
|---|---|
| Final report | `report\main.pdf` (sources `report\main.tex`), full write-up `report\REPORT.md` |
| Every figure and table, with the script that makes it | `figures\README.md` (images and CSV summaries in `figures\`) |
| System diagrams (arch, round lifecycle, SecAgg and failover sequences, aggregation math, deployment tiers) | `figures\diagrams\README.md` |
| Docs from first principles | `docs\README.md` |
| Experiments by id | `python -m dfl.exp --list`; configs in `experiments\`, scenarios in `experiments\chaos\` |
| W&B project (all results) | `iamsid44-iiit-hyderabad/dfl-final` (log in beforehand; keys come from `.env`, never on screen) |
| Private HF dataset with all results | `siddarthg44/dfl-results` |
| Live mirror of an emulation run to W&B | set `DFL_WANDB=1` before the run |
| Upload a finished deployed run | `.\.venv\Scripts\python -m dfl.obs.wandb_sink runs\<RUN>` |

### 7.2 Headline numbers (from the README table; quote, do not embellish)

All measured on the final code, 3 seeds unless stated; deployed runs on 1 to 5 SLURM CPU nodes.

| | Result |
|---|---|
| Emulation = deployment (E0) | In-process emulation and a 10-process gRPC deployment give bit-identical models (3 of 3 seeds); same for deployed FedLoRA adapters |
| Leader failover (E5) | Leader killed in each of 8 phases, plain and SecAgg: 80 of 80 runs pass every checker; new leader in 1.1-1.7 s, next commit 1.7-6.2 s later |
| Raft | Our own Raft passes 10,000 randomized fault schedules (3 replicas) and 2,000 (5 replicas); 5 planted bugs are each caught |
| Integration run | 200 SecAgg+ rounds on CIFAR-10 under repeated leader kills, partitions, pauses and client crashes: all checkers green (24 leader terms, 3,995 updates counted once, 200 aggregates recomputed bit for bit) |
| Secure aggregation (E7) | SecAgg+ per-client cost grows logarithmically (log-log slope 0.2 vs 1.0 for classic); price: aborts above about 10 % dropout |
| Privacy vs robustness (E6) | Robust aggregation over SecAgg groups of size g faces 1 - (1 - f)^g poisoned groups, matched within 2 points by measurement |
| Byzantine robustness (E8) | On CIFAR-10 only Krum and Multi-Krum stop a backdoor (ASR 4-6 % vs 98 % undefended), at a clean-accuracy cost; MNIST results do not transfer |
| Async FedBuff (E11) | Deployed: 97 % accuracy in 14 s vs 36 s for synchronous FedAvg with stragglers |
| Federated LoRA (E10) | Qwen2.5-1.5B on Dolly-15k: all rules 4-5 % below the base model's perplexity and within 0.05 of each other; LoRA uploads 1/84 of full fine-tuning's bytes |
| Unlearning (E12) | Exact rollback reproduces full retraining bit for bit in 21 of 21 runs at 0.67 of the cost |

Also: control traffic is 0.23 % of data traffic in the 200-round run (dashboard Communication panel).

### 7.3 Known limitations (state them before they are asked)

* **C10** (same config and seed, same final hash) is only checked across runs with identical membership; a run
  with a different client set or different drops legitimately differs.
* **SecAgg key-exchange failover aborts the round** (the new leader cannot continue a half-finished key exchange;
  the round is retried). Failover during unmasking is handled (act 3), failover during the key exchange is not.
* **No pre-vote** in our Raft: a node that was partitioned can come back with a higher term and force an extra
  election (a liveness cost; safety is unaffected).
* **FLTrust is emulation-only** (its root set is carved from the test set; not deployed).
* **Bit-identity** needs the same hardware and thread count (act 1).
* **C8** (masked sum = plain sum) cannot be observed in a deployment (plain inputs are never logged by design);
  the unit tests prove it.
* **Byzantine results are workload dependent** (E8: MNIST does not transfer); SecAgg group size g trades privacy
  against robustness by construction (E6).
* SecAgg+ aborts above about 10 % dropout (E7).
* Act 6 backup predates today's code; Tier A and B are shown on loopback and a 2-laptop LAN, not production scale.
* The system trusts a majority of coordinator replicas (crash faults, not Byzantine coordinators).

### 7.4 Likely questions, short answers

| Question | Answer |
|---|---|
| Why Raft instead of one server plus backup? | The coordinator is the single point of failure; consensus gives a single committed history so a takeover is exact (resume the round), not "best effort". |
| Why is the log small? | It stores decisions and hashes (3.1 kB per round); tensors go to the content-addressed blob store (about 30 MB per round). Control traffic is 0.23 % of data. |
| How do you avoid two leaders acting at once? | Terms and fencing: every call carries (term, round_id); stale-term traffic is rejected (C1, C5). |
| What stops double counting after a retry? | Idempotent submit by (round, client); audited by C2. |
| What does the server learn under SecAgg? | Only sums of masked updates; C7 and C9 ensure the reveal rules cannot be bent by a failover. |
| Honest-but-curious or malicious server? | Threat model is an honest-but-curious server; the invariants limit what a crash or failover can leak. Check `docs/README.md` (privacy chapter) before claiming more. |
| How do you know the checkers are right? | They read only logs and blobs after the fact; 5 planted Raft bugs are each caught, and failpoints test them. |
| Is the emulation just a mock? | No, it is the reference; E0 shows bit-identical models with the deployment. |

---

## 8. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `OSError`/address already in use, dashboard on a different port than expected | A previous dashboard or run is alive. The demo picks the next free port and prints it. Find owners: `netstat -ano \| findstr ":8080 :7900"`, then `taskkill /PID <pid> /F`. |
| Windows Defender Firewall prompt appears mid-demo | Choose **Private** networks and Allow. If it is already dismissed: run the `New-NetFirewallRule` command of section 4.1 as admin. |
| LAN agent starts but peer cannot reach it | `Test-NetConnection <IP> -Port 21010` fails: network profile is Public, firewall rule missing, wrong IP (used 127.0.0.1 or a VPN adapter), or the router isolates clients (use a phone hotspot or cable). |
| LAN: agent says plan not found or processes do not start | The plan JSON must be at the same relative path on both machines and the commit identical; start from the repo root with the venv active (`python` must be the venv Python). |
| LAN: coordinator exits at start, "model_path" error | Checkpoint missing on that machine: copy `datasets\checkpoints\demo_small_cnn.safetensors` or drop the `init.model_path=` override. |
| LAN run hangs after the scenario | `python -m dfl.chaos.control --plan runs/_plans/lan_demo.json status`; if stuck: `... shutdown` (agents exit), restart agents, `drive` again. |
| Red banner | Read the table: which `C?` is `FAIL`. A genuine failure is a result; say it, show the evidence, replay. `rounds` red with all checks green usually means a run that was cut short (timeout) or aborted rounds. |
| `L-recovery` / `L-commit-gap` amber or red but C1-C6 green | Liveness monitors: the system was slow or stalled during a partition. Safety held. Explain it as such. |
| Dashboard blank or never connects | Reload (Ctrl+F5). Check the URL (port can differ). Live runs need `DFL_OBS_ADDR=127.0.0.1:<ingest port>` set before the run (the scripts do this); a run you started by hand needs it set. Replay needs no cluster: `--replay runs\<RUN>`. |
| Replay: `ModuleNotFoundError` | System Python 3.10 has no deps. Use `.\.venv\Scripts\python`. |
| `demo.py` finds no backup | `no backup for actN`: record it (`demo.py record actN`) or open another act. |
| Act 1 hash mismatch (red) | Thread-count effect (section 3.1). Re-run; the script already aligns `OMP_NUM_THREADS`. Do not use a different `--clients` than the recording. |
| Windows path problems, `\` vs `/` | Config and plan paths use `/` (`experiments/chaos/...`); PowerShell accepts both. Avoid spaces in new paths; the repo path has spaces, always run from the repo root with relative paths. |
| Activation script blocked | `Set-ExecutionPolicy -Scope Process Bypass` then `.\.venv\Scripts\Activate.ps1`. |
| Stale `runs\_procs` or leftover processes | List DFL processes: `Get-CimInstance Win32_Process -Filter "Name='python.exe'" \| Where-Object CommandLine -match 'dfl\.' \| Select-Object ProcessId, CommandLine`. Stop only those (`Stop-Process -Id <pid> -Force`) when no act is running. Old node-local state: `Remove-Item -Recurse -Force runs\_procs\*` (safe between runs; keep `runs\_demo\backup`). |
| Slow rounds / deadline misses on a weak laptop | Fewer clients (`--clients 4`), or raise the deadline: `--extra round.deadline.fixed_s=60` (last on the line). |
| SLURM: job stays `PD` | `squeue -u $USER -o "%i %T %r"` shows the reason; try fewer nodes (`--nodes=3`) or show the pre-recorded cluster run (section 5.4). |
| SLURM: `python: not found` / agents die immediately | `PY` points to a missing venv; pass `PY=$HOME/team23-dfl/.venv/bin/python` (section 5.2). Read `runs/_slurm/agents-<JOBID>.log`. |
| GPU server: CUDA out of memory | Another user is on that GPU. `nvidia-smi`, pick a free one with `CUDA_VISIBLE_DEVICES`, or use `act6 --smoke` / the replay. |

---

## 9. Teardown after the evaluation

Laptops (each):
```powershell
# stop anything still running (Ctrl+C the act; for LAN: the chaos shutdown)
python -m dfl.chaos.control --plan runs/_plans/lan_demo.json shutdown          # only if a LAN run is alive
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match 'dfl\.' | Select-Object ProcessId, CommandLine
Remove-Item -Recurse -Force runs\_procs\*                                      # node-local state of finished runs
Remove-NetFirewallRule -DisplayName "DFL"                                       # admin; removes the LAN rule
```
Keep `runs\_demo\backup`, `datasets\checkpoints`, and the repo. Close the dashboard windows, restore the power
plan, re-enable OneDrive.

RCE cluster:
```bash
squeue -u $USER ; scancel -u $USER                      # cancel any leftover job
rm -rf ~/team23-dfl/repo/runs/_procs ; ls ~/team23-dfl/repo/runs/_slurm | tail   # old logs are small; keep or delete
```
GPU server: nothing of ours should be running (`nvidia-smi`, `ps -u $USER`); `pkill -u $USER -f dfl` if it is.
The shared venv (`/scratch/shlok/Temp/.venv`) and HF cache (`/data/hf_cache`) are shared with a teammate: leave them.
Remove only your own run directories under `runs/` if space matters.

No git writes from this guide: commit and push yourselves, after the eval.
