"""Gradient inversion (Geiping et al. 2020, "Inverting Gradients"): what can a server rebuild from
a client's FedSGD update?

The attacker knows the model and optimises dummy images so that their gradient points the same
way as the observed update (cosine loss) plus a total-variation prior, with signed Adam. Labels:
inferred from the last-layer bias gradient for a single image (iDLG); assumed known for batches,
which only helps the attacker.

Scenarios, on the McMahan CNN at initialisation, FedSGD (one step, batch B):
  plain_b1     one image, the raw update                         (what a server without SecAgg sees)
  plain_b4     a batch of 4
  noise_<m>    one image, clipped to C, plus N(0, (m C)^2) per coordinate. m = 1/sqrt(14) is one
               client's distributed-DP share at sigma = 1, K = 14 (20 per round); smaller m show
               where the attack starts to fail
  secagg20     the sum of 20 clients' single-image updates, all the server sees under SecAgg;
               inverted as a batch of 20 with all labels known

    python -m dfl.privacy.inversion [seed=0]  ->  runs/<id>_e9inv/{results.json, images.npz}
"""

from __future__ import annotations

import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

from dfl.common.flat import load_flat_
from dfl.common.seeds import derive_seed, rng
from dfl.config import load_config
from dfl.data.datasets import load_dataset
from dfl.plugins.trainers.models import build_model
from dfl.plugins.trainers.sgd import SGDTrainer
from dfl.runs import Run

NOISE_LEVELS = [1e-5, 1e-4, 1e-3, 1e-2, 1 / math.sqrt(14)]


def update_of(model, x, y) -> list[torch.Tensor]:
    """The FedSGD gradient direction; lr only rescales it and the cosine loss ignores scale."""
    loss = F.cross_entropy(model(x), y)
    return [g.detach() for g in torch.autograd.grad(loss, list(model.parameters()))]


def infer_label(grads: list[torch.Tensor]) -> int:
    """iDLG: d loss / d logits = softmax - onehot is negative only at the true label."""
    return int(grads[-1].argmin())


def tv(x: torch.Tensor) -> torch.Tensor:
    return (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()


def invert(model, target: list[torch.Tensor], labels: torch.Tensor, shape, lo: float, hi: float,
           seed: int, steps: int, tv_weight: float = 1e-2) -> torch.Tensor:
    params = list(model.parameters())
    g = torch.Generator(device=labels.device).manual_seed(derive_seed(seed, "invert_init"))
    x = torch.randn(shape, generator=g, device=labels.device).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.1)
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=[int(steps * f) for f in (3 / 8, 5 / 8, 7 / 8)], gamma=0.1)
    tnorm = torch.sqrt(sum((t * t).sum() for t in target))
    for _ in range(steps):
        opt.zero_grad()
        dg = torch.autograd.grad(F.cross_entropy(model(x), labels), params, create_graph=True)
        dot = sum((a * b).sum() for a, b in zip(dg, target, strict=True))
        dnorm = torch.sqrt(sum((a * a).sum() for a in dg))
        obj = 1 - dot / (dnorm * tnorm + 1e-12) + tv_weight * tv(x)
        obj.backward()
        x.grad.sign_()
        opt.step()
        sched.step()
        with torch.no_grad():
            x.clamp_(lo, hi)
    return x.detach()


def _gauss(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    ax = torch.arange(size, dtype=torch.float64) - size // 2
    k = torch.exp(-(ax**2) / (2 * sigma**2))
    k = k / k.sum()
    return (k[:, None] * k[None, :]).view(1, 1, size, size)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Gaussian-window SSIM (Wang et al. 2004) of two [0, 1] grey images."""
    x = torch.as_tensor(a, dtype=torch.float64)[None, None]
    y = torch.as_tensor(b, dtype=torch.float64)[None, None]
    w = _gauss()
    mx, my = F.conv2d(x, w), F.conv2d(y, w)
    sxx = F.conv2d(x * x, w) - mx**2
    syy = F.conv2d(y * y, w) - my**2
    sxy = F.conv2d(x * y, w) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))
    return float(s.mean())


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a - b) ** 2).mean())
    return 99.0 if mse == 0 else 10 * math.log10(1.0 / mse)


def match(truth: np.ndarray, recon: np.ndarray) -> list[tuple[int, int]]:
    """Pair reconstructions with originals to maximise total PSNR (order is not recoverable)."""
    from scipy.optimize import linear_sum_assignment

    cost = np.array([[-psnr(t, r) for r in recon] for t in truth])
    rows, cols = linear_sum_assignment(cost)
    return list(zip(rows.tolist(), cols.tolist(), strict=True))


def main(argv: list[str] | None = None) -> None:
    cfg = load_config(None, ["name=e9inv", "train.model=mnist_cnn", *(argv or [])])
    seed = int(cfg["seed"])
    steps = int(cfg.get("inversion_steps", 3000))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_dataset(cfg["dataset"]["name"]).to(device)
    lo, hi = float(ds.x_train.min()), float(ds.x_train.max())
    to01 = lambda t: ((t - lo) / (hi - lo)).squeeze(1).cpu().numpy()  # noqa: E731

    trainer = SGDTrainer(cfg["train"], ds.input_shape[0], ds.num_classes, device)
    model = build_model(cfg["train"]["model"], ds.input_shape[0], ds.num_classes).to(device)
    load_flat_(model, trainer.init_model(seed))
    shape1 = (1, *ds.x_train.shape[1:])
    pick = rng(seed, "inversion_targets").choice(len(ds.y_train), size=64, replace=False)
    pool = iter(pick.tolist())

    run = Run(cfg)
    results, images = [], {}

    def record(name: str, truth: torch.Tensor, recon: torch.Tensor, **extra) -> None:
        t, r = to01(truth), to01(recon)
        pairs = match(t, r)
        for i, (a, b) in enumerate(pairs):
            results.append({"scenario": name, "image": i, "psnr": psnr(t[a], r[b]), "ssim": ssim(t[a], r[b]),
                            **extra})
        images[f"{name}_truth"] = t[[a for a, _ in pairs]]
        images[f"{name}_recon"] = r[[b for _, b in pairs]]
        last = results[-len(pairs):]
        print(f"{name:<24} psnr={np.mean([x['psnr'] for x in last]):6.2f} "
              f"ssim={np.mean([x['ssim'] for x in last]):.3f}", flush=True)

    # single images: plain, then the same images with clipping and growing noise
    clip_ref = []
    singles = [next(pool) for _ in range(4)]
    for j, idx in enumerate(singles):
        x, y = ds.x_train[idx : idx + 1], ds.y_train[idx : idx + 1]
        grads = update_of(model, x, y)
        clip_ref.append(float(torch.sqrt(sum((g * g).sum() for g in grads))))
        lab = torch.tensor([infer_label(grads)], device=device)
        rec = invert(model, grads, lab, shape1, lo, hi, derive_seed(seed, "b1", j), steps)
        record(f"plain_b1_{j}", x, rec, label_ok=bool(lab.item() == y.item()), noise=0.0)
    c = float(np.median(clip_ref))
    for m in NOISE_LEVELS:
        for j, idx in enumerate(singles):
            x, y = ds.x_train[idx : idx + 1], ds.y_train[idx : idx + 1]
            grads = update_of(model, x, y)
            norm = float(torch.sqrt(sum((g * g).sum() for g in grads)))
            gen = torch.Generator(device=device).manual_seed(derive_seed(seed, "inv_noise", m, j))
            noisy = [g * min(1.0, c / norm) + m * c * torch.randn(g.shape, generator=gen, device=device)
                     for g in grads]
            lab = torch.tensor([infer_label(noisy)], device=device)
            rec = invert(model, noisy, lab, shape1, lo, hi, derive_seed(seed, "noise", m, j), steps)
            record(f"noise_{m:.0e}_{j}", x, rec, label_ok=bool(lab.item() == y.item()), noise=m)

    # a batch of 4, labels known
    for j in range(2):
        idx = torch.as_tensor([next(pool) for _ in range(4)], device=device)
        x, y = ds.x_train[idx], ds.y_train[idx]
        rec = invert(model, update_of(model, x, y), y, x.shape, lo, hi, derive_seed(seed, "b4", j), steps)
        record(f"plain_b4_{j}", x, rec, noise=0.0)

    # SecAgg: the sum of 20 single-image updates, which is 20 x the batch-20 gradient
    for j in range(2):
        idx = torch.as_tensor([next(pool) for _ in range(20)], device=device)
        x, y = ds.x_train[idx], ds.y_train[idx]
        total = [sum(gs) for gs in zip(*(update_of(model, x[i : i + 1], y[i : i + 1]) for i in range(20)),
                                       strict=True)]
        rec = invert(model, total, y, x.shape, lo, hi, derive_seed(seed, "sa", j), steps)
        record(f"secagg20_{j}", x, rec, noise=0.0)

    run.write_json("results.json", results)
    np.savez_compressed(run.dir / "images.npz", **images)
    run.finish(clip=c, steps=steps, noise_levels=NOISE_LEVELS)
    print(f"run {run.run_id} -> {run.dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
