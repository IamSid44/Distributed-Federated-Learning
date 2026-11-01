"""The live demo (workflow section 13): five acts, each one chaos scenario ending on the checkers.

    python -m dfl.demo prepare          # once: pre-trained checkpoints every act starts from
    python -m dfl.dashboard             # in another terminal; it follows the newest run
    python -m dfl.demo act1             # ... act2, act3, act4, act5  (act4 runs FedAvg, then the defence)
    make demo ACT=1                     # the same on Linux / the lab server

Every act is idempotent: it starts a fresh deployment from its checkpoint, so an act can be
rerun (or switched to its recorded backup) at any time.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from dfl.data.datasets import DATA_ROOT

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "experiments" / "demo"
CKPT = DATA_ROOT / "checkpoints"

ACTS = {
    "act1": (["act1_spec.yaml"], "Act 1: it works, and it copes. Watch client c004 go late after its link is "
                                 "throttled, then c001 die; rounds keep committing with K = 3."),
    "act2": (["act2_failover.yaml"], "Act 2: the leader dies mid-aggregation in round 2. Watch the election; "
                                     "the new leader recomputes, C2 and C3 stay green."),
    "act3": (["act3_privacy.yaml"], "Act 3: the server is the threat. Show figures/e9_inversion.png, then SecAgg "
                                    "with the leader killed during unmasking: C7 and C9 stay green."),
    "act4": (["act4_backdoor.yaml", "act4_defended.yaml"],
             "Act 4: 3 of 20 clients plant a backdoor. First plain FedAvg (ASR climbs), then grouped "
             "robust aggregation (ASR stays low, accuracy holds)."),
    "act5": (["act5_fedlora.yaml"], "Act 5: the same control plane federates LoRA adapters on Qwen2.5-0.5B. "
                                    "Bytes per round on the dashboard, then a prompt before vs after."),
}


def _emulate(name: str, overrides: list[str]) -> Path:
    from dfl.emulation import run as emu

    run_id = emu.main(["--config", str(ROOT / "experiments" / "spec_base.yaml"), "--quiet", f"name={name}",
                       *overrides])
    return next(ROOT.glob(f"runs/{run_id}"))


def prepare() -> None:
    """Checkpoints the acts start from (a few minutes on the GPU)."""
    CKPT.mkdir(parents=True, exist_ok=True)
    d = _emulate("demo_ckpt_cnn", ["rounds=5", "split.kind=dirichlet", "split.alpha=0.5", "train.local_epochs=1"])
    shutil.copy(d / "final_model.safetensors", CKPT / "demo_mnist_cnn.safetensors")
    d = _emulate("demo_ckpt_small", ["rounds=5", "clients.n=20", "round.min_participants=10", "split.kind=dirichlet",
                                     "split.alpha=0.5", "train.model=small_cnn", "train.local_epochs=1"])
    shutil.copy(d / "final_model.safetensors", CKPT / "demo_small_cnn.safetensors")
    adapters = sorted(ROOT.glob("runs/*_e10dep_*/adapter.pt"))  # the emulated twin of the E10 deployment
    if adapters:
        shutil.copy(adapters[-1], CKPT / "demo_fedlora_ffa.pt")
    else:
        from dfl.fedlora import run as fl

        run_id = fl.main(["--config", str(ROOT / "experiments" / "e10" / "deploy.yaml"), "name=demo_ckpt_lora"])
        shutil.copy(next(ROOT.glob(f"runs/{run_id}")) / "adapter.pt", CKPT / "demo_fedlora_ffa.pt")
    print(f"checkpoints in {CKPT}: {sorted(p.name for p in CKPT.iterdir())}")


def _prompts_before_after(run_dir: Path) -> None:
    """Act 5 finale: one prompt per domain, base model vs the deployed federated adapter."""
    import torch
    import yaml

    from dfl.common.serialize import bytes_to_vector
    from dfl.fedlora.lora import LoRATrainer
    from dfl.fedlora.run import PROMPTS, complete

    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    meta = json.loads((run_dir / "meta.json").read_text())
    blob = None
    for b in sorted((Path(cfg["deploy"]["state_dir"]).parent / "blobs").glob("b*")):
        p = b / meta["final_model_blob"][:2] / meta["final_model_blob"]
        if p.exists():
            blob = bytes_to_vector(p.read_bytes())
    if blob is None:
        return
    from transformers import AutoTokenizer

    fl = cfg["fedlora"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = LoRATrainer(fl, device, int(cfg["seed"]))
    tok = AutoTokenizer.from_pretrained(fl["model"])
    for dom in ("math", "medical"):
        tr.load(tr.init_model(int(cfg["seed"])) * 0)
        before = complete(tr.model, tok, PROMPTS[dom], device, 50)
        tr.load(blob)
        after = complete(tr.model, tok, PROMPTS[dom], device, 50)
        print(f"\n--- {dom} ---\nprompt: {PROMPTS[dom]!r}\nbase model:     {before.strip()!r}\n"
              f"after federation: {after.strip()!r}")


def act(name: str) -> int:
    from dfl.chaos import engine

    files, narration = ACTS[name]
    print(f"\n=== {narration}\n", flush=True)
    code = 0
    for f in files:
        print(f"--- scenario {f}", flush=True)
        code |= engine.main([str(DEMO / f)])
    if name == "act5":
        runs = sorted(ROOT.glob("runs/*_demo_act5_deploy_*"))
        if runs:
            _prompts_before_after(runs[-1])
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prepare", *ACTS])
    a = ap.parse_args(argv)
    if a.what == "prepare":
        prepare()
        return 0
    return act(a.what)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
