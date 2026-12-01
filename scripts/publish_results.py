"""Publish the project's results off-git: a private Hugging Face dataset repo and/or a W&B project.

    python scripts/publish_results.py hf --repo <user>/dfl-results            # figures, archives, report, slides
    python scripts/publish_results.py wandb [--project dfl]                   # summary tables + figures
    python scripts/publish_results.py wandb --runs "runs/2026*_e1_*"          # + raw runs (dfl.obs.wandb_sink)

Credentials come from `hf auth login` / HF_TOKEN and `wandb login` / WANDB_API_KEY; nothing is stored here.
The HF repo is created private; `metrics.jsonl` in `runs/` stays the source of truth.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CARD = """---
license: mit
pretty_name: DFL results
tags: [federated-learning, distributed-systems, raft, secure-aggregation]
---
# Distributed Federated Learning: results

Result figures, summary tables and raw run archives of the Distributed Systems course project
"Distributed Federated Learning with a Replicated Coordinator, Secure Aggregation and Byzantine
Robustness". Each run directory in `archives/*.tar.gz` holds `config.yaml`, `meta.json` (git SHA,
config hash), `metrics.jsonl` and the final model hash; `figures/` were made only by `analysis/*.py`
from those runs. See `figures/README.md` for the index.
"""


def publish_hf(repo: str, include_archives: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=repo,
                    repo_type="dataset", commit_message="dataset card")
    api.upload_folder(folder_path=ROOT / "figures", path_in_repo="figures", repo_id=repo,
                      repo_type="dataset", commit_message="figures and summary tables")
    extra = [ROOT / "report" / "main.pdf", ROOT / "report" / "REPORT.md"]
    extra += [Path(p) for p in glob.glob(str(ROOT / "presentation" / "*.pptx"))]
    if include_archives:
        extra += [Path(p) for p in glob.glob(str(ROOT / "runs" / "_archive" / "*.tar.gz"))]
    for f in extra:
        if f.exists():
            sub = "archives" if f.suffix == ".gz" else f.parent.name
            api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{sub}/{f.name}", repo_id=repo,
                            repo_type="dataset", commit_message=f"add {f.name}")
            print("uploaded", f.relative_to(ROOT))
    print(f"https://huggingface.co/datasets/{repo} (private)")


def publish_wandb(project: str, entity: str | None, runs: list[str]) -> None:
    import pandas as pd

    import wandb

    run = wandb.init(project=project, entity=entity, name="figures-and-summaries",
                     id="figures-and-summaries", resume="allow", job_type="results")
    figs = ROOT / "figures"
    for csv in sorted(figs.glob("*.csv")):
        try:
            df = pd.read_csv(csv)
        except Exception as e:  # noqa: BLE001
            print("skip", csv.name, e, file=sys.stderr)
            continue
        run.log({f"tables/{csv.stem}": wandb.Table(dataframe=df)})
    for png in sorted(figs.rglob("*.png")):
        key = png.relative_to(figs).with_suffix("").as_posix()
        run.log({f"figures/{key}": wandb.Image(str(png))})
    art = wandb.Artifact("dfl-figures", type="results")
    art.add_dir(str(figs))
    run.log_artifact(art)
    run.finish()
    if runs:
        os.environ["DFL_WANDB"] = "1"
        from dfl.obs import wandb_sink

        wandb_sink.main(runs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hf")
    h.add_argument("--repo", required=True, help="<user>/<name>, created private")
    h.add_argument("--no-archives", action="store_true")
    w = sub.add_parser("wandb")
    w.add_argument("--project", default=os.environ.get("DFL_WANDB_PROJECT", "dfl"))
    w.add_argument("--entity", default=os.environ.get("DFL_WANDB_ENTITY"))
    w.add_argument("--runs", nargs="*", default=[], help="run dirs or globs to sync as individual runs")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    if a.cmd == "hf":
        publish_hf(a.repo, not a.no_archives)
    else:
        os.environ.setdefault("DFL_WANDB_PROJECT", a.project)
        publish_wandb(a.project, a.entity, a.runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
