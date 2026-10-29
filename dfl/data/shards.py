"""Write one shard file per client, so a deployed worker loads only its own data.

    python -m dfl.data.shards --config experiments/e1/iid.yaml

Files land in <DATA_ROOT>/shards/<key>/c000.pt ..., where <key> hashes exactly
the settings that determine the split (dataset, split, N, seed). A client can
therefore locate its file without ever loading the full dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dfl.common.hashing import json_hash
from dfl.config import load_config
from dfl.data.datasets import DATA_ROOT, load_dataset
from dfl.data.split import client_id, split_for_run


def shard_dir(cfg: dict) -> Path:
    key = json_hash({"dataset": cfg["dataset"], "split": cfg["split"],
                     "n": int(cfg["clients"]["n"]), "seed": int(cfg["seed"])})[:16]
    return DATA_ROOT / "shards" / f"{cfg['dataset']['name']}_{key}"


def write_shards(cfg: dict) -> Path:
    out = shard_dir(cfg)
    if (out / "manifest.json").exists():
        return out
    ds = load_dataset(cfg["dataset"]["name"])
    labels = ds.y_train.numpy()
    split = split_for_run(cfg, labels)
    out.mkdir(parents=True, exist_ok=True)
    for i, ix in enumerate(split.indices):
        t = torch.as_tensor(ix)
        torch.save({"client_id": client_id(i), "x": ds.x_train[t].clone(), "y": ds.y_train[t].clone(),
                    "num_classes": ds.num_classes, "split_sha256": split.digest()},
                   out / f"{client_id(i)}.pt")
    (out / "manifest.json").write_text(json.dumps(split.manifest(labels, ds.num_classes), indent=1))
    return out


def load_shard(cfg: dict, index: int) -> dict:
    path = shard_dir(cfg) / f"{client_id(index)}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m dfl.data.shards --config ...` first")
    return torch.load(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    print(write_shards(load_config(a.config, a.overrides)))


if __name__ == "__main__":
    main()
