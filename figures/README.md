# Figures and summary tables

Every file here was produced by a script in [`analysis/`](../analysis) from the run directories under `runs/`, which are not committed. Per-run CSVs (`e0`, `e1`, `cifar_e1`, `femnist_e1`, `e5_runs`, `e8`, `cifar_e8`, `e10dep`) list the run id of every run behind them; the other summary CSVs are aggregated over seeds, and their runs are found by the experiment name in the run directory. The raw runs are archived in the Hugging Face dataset [`siddarthg44/dfl-results`](https://huggingface.co/datasets/siddarthg44/dfl-results) (extract into `runs/` to regenerate). To regenerate a figure, run the experiment (`python -m dfl.exp <ID>`, see [docs/06](../docs/06-experiments-and-results.md)) and then its analysis script. The `cifar_`, `femnist_` and `mnist_` prefixes mark dataset variants of the same experiment; files without a prefix are the MNIST baseline unless stated.

| Experiment | Files | What they show | Script |
|---|---|---|---|
| E0 emulation = deployment | `e0_modes.png`, `e0_summary.csv` | per-round accuracy in both modes; final model hashes (3 of 3 seeds bit-identical) | `analysis/e0.py` |
| E1 non-IID vs centralized | `e1_*`, `cifar_e1_*`, `femnist_e1_*` | accuracy per round for IID, Dirichlet 1.0 / 0.5 / 0.1, two classes per client, natural writer split | `analysis/e1.py` |
| E2 weighting and FedProx | `e2_*`, `cifar_e2_*` | final accuracy by weighting rule and FedProx μ under each skew | `analysis/e2.py` |
| E3 local epochs | `e3_*`, `cifar_e3_*` | rounds and bytes to a target accuracy by local epochs | `analysis/e3.py` |
| E4 stragglers and K | `e4_*`, `cifar_e4_*` | time to target, aborted rounds and liveness by straggler slowdown and K | `analysis/e4.py` |
| E5 leader failover | `e5_failover.png`, `e5_summary.csv`, `e5_runs.csv` | election time and time to next commit per failpoint (80 runs, all checkers green) | `analysis/e5.py` |
| Integration run, systems view | `sys_integration.png`, `sys_summary.csv`, `sys_faults.csv` | 200 SecAgg+ rounds under mixed chaos: round timeline with faults, phase breakdown, cost of each leader fault | `analysis/systems.py` |
| E6 privacy vs robustness | `e6_*`, `cifar_e6_*` | backdoor success and clean accuracy by SecAgg group size g, with the predicted poisoned-group fraction 1 − (1 − f)^g | `analysis/e6.py` |
| E7 SecAgg cost | `e7_secagg_cost.png`, `e7_summary.csv` | per-client CPU and traffic and server time against n, classic SecAgg vs SecAgg+ vs plain | `analysis/e7.py` |
| E8 attacks vs defenses | `e8_*`, `cifar_e8_*` | backdoor success (ASR) and clean accuracy for each attack × defense × attacker fraction | `analysis/e8.py` |
| E9 privacy | `e9_inversion.*`, `e9_accuracy_vs_epsilon.png`, `e9_summary.csv`, `e9_shadow.csv`, `cifar_e9_*` | gradient inversion PSNR/SSIM; accuracy against ε for central and distributed DP; threshold and shadow-model MIA | `analysis/e9.py` |
| E10 FedLoRA, 1.5B headline (final) | `e10hv_*` | test perplexity per round and at the best-validation round; bytes per round per rule | `analysis/e10.py --prefix e10hv` |
| E10 FedLoRA, earlier runs | `e10h_*` (50-round headline, superseded: over-trains), `e10s_*` (0.5B sweep) | perplexity per round and per Dolly category; bytes per round | `analysis/e10.py --prefix e10h` / `e10s` |
| E10 flat adapters and deployment | `e10flat_*`, `e10dep_deployment.csv` | 6-domain flat-adapter grid; sample completions before and after (`e10flat_demo.md`); deployed adapter vs its emulated twin (bit-identical) | `analysis/e10.py flat`, `analysis/e10.py deployed` |
| E11 FedBuff | `e11_async_vs_sync.png`, `e11_summary.csv`, `e11_deploy.png`, `e11_deploy_summary.csv` | time to accuracy for sync, over-selection and FedBuff, emulated and deployed | `analysis/e11.py` |
| E12 unlearning | `e12_unlearning.png`, `e12_summary.csv`, `e12_variants.*` | canary MIA AUC, accuracy and cost of retrain, exact rollback and FedEraser; the sweep over join round, epochs and Δt | `analysis/e12.py` |
| E13 compression | `e13_*`, `mnist_e13_*` | accuracy against bytes for each compressor, with and without error feedback; CHOCO-gossip | `analysis/e13.py` |
| E14 gossip and SWIM | `e14_*` | accuracy against messages and spectral gap per topology; churn and crashes; SWIM detection time and false deaths | `analysis/e14.py` |
