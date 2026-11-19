"""E0: do emulation and deployment agree? Same config and seed, in-process vs separate processes
over gRPC. Compares final model hashes, the largest weight difference, and accuracy per round.

    python analysis/e0.py   ->  figures/e0_modes.png, figures/e0_summary.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, RUNS  # noqa: E402

from dfl.common.serialize import bytes_to_vector  # noqa: E402


def runs(kind: str) -> dict[int, Path]:
    out = {}
    for d in RUNS.glob("*_e0_s*"):
        if not (d / "meta.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if cfg["name"].endswith(f"_{kind}"):
            out[int(cfg["seed"])] = d
    return out


def deployed_model(d: Path):
    meta = json.loads((d / "meta.json").read_text())
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    # merged run layout first (runs/<id>/blobs, where the final model survives dfl.deploy.prune), then the
    # launcher's node-local directory of an unmerged run
    roots = [d / "blobs", Path(cfg["deploy"]["state_dir"]).parent / "blobs"]
    for b in (b for root in roots for b in sorted(root.glob("b*"))):
        p = b / meta["final_model_blob"][:2] / meta["final_model_blob"]
        if p.exists():
            return bytes_to_vector(p.read_bytes())
    return None


def main() -> None:
    emu, dep = runs("emulation"), runs("deploy")
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for seed in sorted(set(emu) & set(dep)):
        me, md = (json.loads((x / "meta.json").read_text()) for x in (emu[seed], dep[seed]))
        we = bytes_to_vector((emu[seed] / "final_model.safetensors").read_bytes())
        wd = deployed_model(dep[seed])
        diff = float((we - wd).abs().max()) if wd is not None else float("nan")
        rows.append({"seed": seed, "identical_hash": me["final_model_sha256"] == md["final_model_sha256"],
                     "max_abs_weight_diff": diff, "acc_emulation": me["final_test_acc"],
                     "acc_deployment": md["final_test_acc"], "emulation_run": emu[seed].name,
                     "deployment_run": dep[seed].name})  # a merged deployment's meta says "run"
        for x, style, label in ((emu[seed], "-", "emulation"), (dep[seed], "--", "deployment")):
            m = pd.read_json(x / "metrics.jsonl", lines=True).dropna(subset=["test_acc"])
            col = "committed_round" if "committed_round" in m else "round_id"
            ax.plot(m[col], m["test_acc"], style, label=f"{label}, seed {seed}")
    if not rows:
        raise SystemExit("no matching E0 runs")
    df = pd.DataFrame(rows)
    FIGS.mkdir(exist_ok=True)
    df.to_csv(FIGS / "e0_summary.csv", index=False)
    ax.set(xlabel="round", ylabel="test accuracy", title="E0: emulation vs deployment, same seed")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "e0_modes.png", dpi=150)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
