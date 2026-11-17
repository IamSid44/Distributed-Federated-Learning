"""Shadow-model membership inference (Shokri et al. 2017) against the E9 final models.

The attacker has data from the same distribution that the target never trained on (here: half
of the test set). It trains shadow models that imitate the target's training, so it knows
exactly which samples each shadow saw, and fits an attack classifier on the shadows' outputs:
features of a sample under a model (top-3 softmax, the loss on its true label, the true-label
probability, the margin) -> member or not. The classifier is then pointed at every target model,
with samples of the target's training split as members and the other half of the test set as non-members.

Every E9 run saves its final model (final_model.safetensors), so the attack runs after the grid and
costs one pass per model. The targets are the finished runs whose config name starts with
`<prefix>_` (e9 = the MNIST grid, cifar_e9 = the CIFAR grid), optionally narrowed with --only; the
dataset and the shadow architecture come from the targets' config (all targets must share the
dataset). Shadows imitate the no-DP setting (the attacker's best case); DP should push the AUC to 0.5
whatever the attacker does.

    python -m dfl.privacy.shadow [--prefix e9] [--only c20] [--shadows 4]  ->  runs/<id>_e9shadow/results.json
    python -m dfl.privacy.shadow --prefix cifar_e9 --lr 0.05                ->  runs/<id>_cifar_e9shadow/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from dfl.common.flat import load_flat_
from dfl.common.seeds import derive_seed, rng, set_global_determinism
from dfl.common.serialize import load_vector
from dfl.config import load_config
from dfl.data.datasets import TensorDataset, load_dataset
from dfl.data.split import split_for_run
from dfl.plugins.trainers.models import build_model
from dfl.privacy.mia import auc
from dfl.runs import RUNS_ROOT, Run


@torch.no_grad()
def features(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 4096) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(y), bs):
        logits = model(x[i : i + bs])
        p = F.softmax(logits, dim=1)
        top = p.sort(dim=1, descending=True).values[:, :3]
        loss = F.cross_entropy(logits, y[i : i + bs], reduction="none")
        true_p = p.gather(1, y[i : i + bs, None]).squeeze(1)
        margin = true_p - p.scatter(1, y[i : i + bs, None], 0.0).max(dim=1).values
        out.append(torch.cat([top, loss[:, None], true_p[:, None], margin[:, None]], dim=1))
    return torch.cat(out)


def train_shadow(x: torch.Tensor, y: torch.Tensor, seed: int, epochs: int, lr: float, device,
                 model: str = "small_cnn", num_classes: int = 10) -> torch.nn.Module:
    torch.manual_seed(derive_seed(seed, "shadow_init"))
    m = build_model(model, x.shape[1], num_classes).to(device)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(derive_seed(seed, "shadow_batches"))
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(y), generator=g).to(device)
        for i in range(0, len(y), 32):
            idx = perm[i : i + 32]
            loss = F.cross_entropy(m(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return m


class AttackModel(torch.nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net(f).squeeze(1)


def fit_attack(f_train: torch.Tensor, y_train: torch.Tensor, steps: int = 300):
    """(attack model, feature mean, feature std, AUC on the shadows' own data)."""
    mu, sd = f_train.mean(0), f_train.std(0) + 1e-6
    torch.manual_seed(derive_seed(0, "attack_init"))
    att = AttackModel(f_train.shape[1]).to(f_train.device)
    opt = torch.optim.Adam(att.parameters(), lr=1e-3)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(att((f_train - mu) / sd), y_train)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        s = att((f_train - mu) / sd)
        shadow_auc = auc(s[y_train == 1].cpu().numpy(), s[y_train == 0].cpu().numpy())
    return att, mu, sd, shadow_auc


def target_runs(prefix: str, only: list[str] | None = None, root: Path | None = None) -> list[tuple[Path, dict]]:
    """Finished runs named `<prefix>_*` (optionally containing one of `only`) that saved a final model."""
    root = RUNS_ROOT if root is None else root
    out = []
    for d in sorted(root.glob(f"*_{prefix}_*")):
        if not (d / "final_model.safetensors").exists() or not (d / "meta.json").exists():
            continue
        rc = yaml.safe_load((d / "config.yaml").read_text())
        name = str(rc.get("name", ""))
        if name.startswith(prefix + "_") and (not only or any(o in name for o in only)):
            out.append((d, rc))
    return out


def attack(targets: list[tuple[Path, dict]], ds: TensorDataset, device: torch.device, shadows: int = 4,
           epochs: int = 30, n: int = 2500, lr: float = 0.1, model: str | None = None) -> tuple[list[dict], float]:
    """Train the shadows and the attack on half A of the test set, score every target. (rows, shadow AUC)."""
    perm = torch.as_tensor(rng(0, "shadow_split").permutation(len(ds.y_test)), device=device)
    pool_a, pool_b = perm[: len(perm) // 2], perm[len(perm) // 2:]
    n = min(n, len(pool_a) // 2, len(pool_b))
    model = model or targets[0][1]["train"]["model"]
    in_ch = ds.input_shape[0]

    feats, labels = [], []
    for s in range(shadows):
        p = pool_a[torch.as_tensor(rng(0, "shadow", s).permutation(len(pool_a)), device=device)]
        inn, out = p[:n], p[n : 2 * n]
        m = train_shadow(ds.x_test[inn], ds.y_test[inn], s, epochs, lr, device, model, ds.num_classes)
        feats += [features(m, ds.x_test[inn], ds.y_test[inn]), features(m, ds.x_test[out], ds.y_test[out])]
        labels += [torch.ones(len(inn)), torch.zeros(len(out))]
        with torch.no_grad():
            ev = pool_b[:2000]
            acc = float((m(ds.x_test[ev]).argmax(1) == ds.y_test[ev]).float().mean())
        print(f"shadow {s} ({model}): test acc {acc:.4f}", flush=True)
    att, mu, sd, shadow_auc = fit_attack(torch.cat(feats), torch.cat(labels).to(device))
    print(f"attack model: AUC on its own shadow data {shadow_auc:.3f}", flush=True)

    rows = []
    nonmem = pool_b[:n]
    labels_np = ds.y_train.cpu().numpy()
    for d, rc in targets:
        target = build_model(rc["train"]["model"], in_ch, ds.num_classes).to(device)
        load_flat_(target, load_vector(d / "final_model.safetensors", device))
        # members: training samples of the run's clients (with q >= 0.02 and 100+ rounds, nearly all took part)
        idx = np.concatenate(split_for_run(rc, labels_np).indices)
        mem = torch.as_tensor(rng(0, "shadow_members", d.name).choice(idx, size=min(n, len(idx)), replace=False),
                              device=device)
        with torch.no_grad():
            s_in = att((features(target, ds.x_train[mem], ds.y_train[mem]) - mu) / sd).cpu().numpy()
            s_out = att((features(target, ds.x_test[nonmem], ds.y_test[nonmem]) - mu) / sd).cpu().numpy()
        meta = json.loads((d / "meta.json").read_text())
        rows.append({"run": d.name, "name": rc["name"], "seed": rc["seed"], "shadow_auc": auc(s_in, s_out),
                     "epsilon": meta.get("epsilon"), "sigma": (rc.get("dp") or {}).get("sigma"),
                     "final_test_acc": meta.get("final_test_acc")})
        print(f"{rc['name']} seed {rc['seed']}: shadow-model MIA AUC {rows[-1]['shadow_auc']:.3f}", flush=True)
    return rows, shadow_auc


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Shadow-model membership inference against finished E9 runs")
    ap.add_argument("--prefix", default="e9", help="target run-name prefix: e9 (MNIST grid), cifar_e9, ...")
    ap.add_argument("--only", nargs="*", help="keep targets whose name contains one of these strings")
    ap.add_argument("--shadows", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.1, help="shadow SGD learning rate")
    ap.add_argument("--model", help="shadow architecture (default: the targets' train.model)")
    ap.add_argument("--n", type=int, default=2500, help="samples per shadow (in) and per side when scoring")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    a = ap.parse_args(argv)

    targets = target_runs(a.prefix, a.only)
    if not targets:
        raise SystemExit(f"no finished runs named {a.prefix}_* with a final_model.safetensors under {RUNS_ROOT}")
    names = {rc["dataset"]["name"] for _, rc in targets}
    if len(names) != 1:
        raise SystemExit(f"targets mix datasets {sorted(names)}; narrow them with --prefix / --only")
    dataset: str = names.pop()
    cfg: dict[str, Any] = load_config(None, [f"name={a.prefix}shadow", "seed=0", f"dataset.name={dataset}"])
    set_global_determinism(0)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ds = load_dataset(dataset).to(device)
    rows, shadow_auc = attack(targets, ds, device, a.shadows, a.epochs, a.n, a.lr, a.model)

    run = Run(cfg)
    run.write_json("results.json", rows)
    run.finish(prefix=a.prefix, dataset=dataset, shadows=a.shadows, epochs=a.epochs,
               attack_auc_on_shadows=shadow_auc, targets=len(rows))
    print(f"run {run.run_id} -> {run.dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
