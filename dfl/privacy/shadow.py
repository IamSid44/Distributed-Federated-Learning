"""Shadow-model membership inference (Shokri et al. 2017) against the E9 final models.

The attacker has data from the same distribution that the target never trained on (here: half
of the MNIST test set). It trains shadow models that imitate the target's training, so it knows
exactly which samples each shadow saw, and fits an attack classifier on the shadows' outputs:
features of a sample under a model (sorted softmax, the loss on its true label, the margin) ->
member or not. The classifier is then pointed at every target model, with the target's training
samples as members and the other half of the test set as non-members.

Every E9 run saved its final model, so the attack runs after the grid and costs one pass per
model. Shadows imitate the no-DP setting (the attacker's best case); DP should push the AUC to
0.5 whatever the attacker does.

    python -m dfl.privacy.shadow [--shadows 4]   ->  runs/<id>_e9shadow/results.json
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from dfl.common.flat import load_flat_
from dfl.common.seeds import derive_seed, rng, set_global_determinism
from dfl.common.serialize import load_vector
from dfl.config import load_config
from dfl.data.datasets import load_dataset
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


def train_shadow(x: torch.Tensor, y: torch.Tensor, seed: int, epochs: int, lr: float, device) -> torch.nn.Module:
    torch.manual_seed(derive_seed(seed, "shadow_init"))
    m = build_model("small_cnn", x.shape[1], 10).to(device)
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shadows", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n", type=int, default=2500, help="samples per shadow (in) and per side when scoring")
    a = ap.parse_args(argv)
    cfg = load_config(None, ["name=e9shadow", "seed=0"])
    set_global_determinism(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_dataset("mnist").to(device)

    # The attacker's data: test set half A. Scoring non-members: half B, never touched by anyone.
    perm = torch.as_tensor(rng(0, "shadow_split").permutation(len(ds.y_test)), device=device)
    pool_a, pool_b = perm[: len(perm) // 2], perm[len(perm) // 2:]

    feats, labels = [], []
    for s in range(a.shadows):
        p = pool_a[torch.as_tensor(rng(0, "shadow", s).permutation(len(pool_a)), device=device)]
        inn, out = p[: a.n], p[a.n : 2 * a.n]
        m = train_shadow(ds.x_test[inn], ds.y_test[inn], s, a.epochs, 0.1, device)
        feats += [features(m, ds.x_test[inn], ds.y_test[inn]), features(m, ds.x_test[out], ds.y_test[out])]
        labels += [torch.ones(len(inn)), torch.zeros(len(out))]
        acc = float((m(ds.x_test[pool_b[:2000]]).argmax(1) == ds.y_test[pool_b[:2000]]).float().mean())
        print(f"shadow {s}: test acc {acc:.4f}", flush=True)
    f_train = torch.cat(feats)
    y_train = torch.cat(labels).to(device)
    mu, sd = f_train.mean(0), f_train.std(0) + 1e-6
    torch.manual_seed(derive_seed(0, "attack_init"))
    att = AttackModel(f_train.shape[1]).to(device)
    opt = torch.optim.Adam(att.parameters(), lr=1e-3)
    for _ in range(300):
        loss = F.binary_cross_entropy_with_logits(att((f_train - mu) / sd), y_train)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        shadow_auc = auc(att((f_train - mu) / sd)[y_train == 1].cpu().numpy(),
                         att((f_train - mu) / sd)[y_train == 0].cpu().numpy())
    print(f"attack model: AUC on its own shadow data {shadow_auc:.3f}", flush=True)

    results = []
    nonmem = pool_b[: a.n]
    for d in sorted(RUNS_ROOT.glob("*_e9_c*")):
        if not (d / "final_model.safetensors").exists() or not (d / "meta.json").exists():
            continue
        rc = yaml.safe_load((d / "config.yaml").read_text())
        model = build_model(rc["train"]["model"], 1, 10).to(device)
        load_flat_(model, load_vector(d / "final_model.safetensors", device))
        # members: training samples of clients that took part (with q >= 0.02 and 100 rounds, nearly all)
        split = split_for_run(rc, ds.y_train.cpu().numpy())
        idx = np.concatenate(split.indices)
        mem = torch.as_tensor(rng(0, "shadow_members", d.name).choice(idx, size=a.n, replace=False), device=device)
        with torch.no_grad():
            s_in = att((features(model, ds.x_train[mem], ds.y_train[mem]) - mu) / sd).cpu().numpy()
            s_out = att((features(model, ds.x_test[nonmem], ds.y_test[nonmem]) - mu) / sd).cpu().numpy()
        results.append({"run": d.name, "name": rc["name"], "seed": rc["seed"], "shadow_auc": auc(s_in, s_out)})
        print(f"{rc['name']} seed {rc['seed']}: shadow-model MIA AUC {results[-1]['shadow_auc']:.3f}", flush=True)

    run = Run(cfg)
    run.write_json("results.json", results)
    run.finish(shadows=a.shadows, epochs=a.epochs, attack_auc_on_shadows=shadow_auc, targets=len(results))
    print(f"run {run.run_id} -> {run.dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
