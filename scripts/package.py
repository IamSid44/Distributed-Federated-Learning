"""Build the course submission zip.

    python scripts/package.py [--out DFL_Team23_Submission.zip] [--no-archives]

Layout of the zip (one top-level folder):

    DFL_Team23_Submission/
      SUBMISSION.md                 what is where
      Report_DFL.pdf                report/main.pdf
      Presentation_DFL.pptx         presentation/DFL_presentation.pptx
      DEMO_GUIDE.md                 live-evaluation runbook
      source/                       the repository: every git-tracked file plus new files git does not ignore,
                                    the generated gRPC modules (dfl/proto/*_pb2*.py, gitignored but needed to run),
                                    and, unless --no-archives, the results-only run archives (runs/_archive/*.tar.gz)

Never included: .env (secrets), .venv, datasets/, runs/ (except the archives), caches, presentation previews.
The script refuses to build if a file that looks like a secret would be included.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP = "DFL_Team23_Submission"
SECRET_NAMES = {".env", "credentials.json", "id_rsa", "id_ed25519"}
SKIP_PREFIXES = ("presentation/previews/",)
# deliverables are also kept under source/ (its README links to them)
TOP_LEVEL_ONLY: set[str] = set()  # keep source/ complete so its README links resolve

SUBMISSION_MD = """# DFL: Distributed Federated Learning with a Replicated Coordinator,
# Secure Aggregation and Byzantine Robustness

Distributed Systems course project, Topic 26. Siddarth Gottumukkula (2023102040), Shlok Sand (2023111017).

| File | What |
|---|---|
| `Report_DFL.pdf` | Final report |
| `Presentation_DFL.pptx` | 10-minute presentation with speaker notes |
| `DEMO_GUIDE.md` | Live-demo runbook: one laptop (offline), two laptops on a LAN, SLURM cluster, GPU server |
| `source/` | Source code and documentation; start with `source/README.md` |
| `source/report/` | LaTeX sources of the report and the Markdown results write-up `REPORT.md` |
| `source/figures/` | Every result figure and summary table, and `figures/diagrams/` (system and protocol diagrams) |
| `source/runs/_archive/` | Raw results of every run behind the figures (config, provenance, per-round metrics) |

Quick start (Windows PowerShell, from `source/`):

```
python -m venv .venv
.\\.venv\\Scripts\\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\\.venv\\Scripts\\python -m pip install -e ".[dev,llm,dash]"
.\\.venv\\Scripts\\python -m pytest -q
.\\.venv\\Scripts\\python scripts\\demo\\demo.py prepare
.\\.venv\\Scripts\\python scripts\\demo\\demo.py act2
```
"""


def repo_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout.splitlines()
    files = [f for f in out if (ROOT / f).is_file() and not f.startswith(SKIP_PREFIXES)
             and f not in TOP_LEVEL_ONLY]
    files += [p.relative_to(ROOT).as_posix() for p in (ROOT / "dfl" / "proto").glob("*_pb2*.py")]
    return sorted(set(files))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT.parent / f"{TOP}.zip"))
    ap.add_argument("--no-archives", action="store_true", help="leave out runs/_archive/*.tar.gz")
    a = ap.parse_args()

    files = repo_files()
    if not a.no_archives:
        files += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "runs" / "_archive").glob("*.tar.gz"))
    bad = [f for f in files if Path(f).name in SECRET_NAMES or Path(f).name.endswith(".env")]
    if bad:
        print("refusing to package secret-looking files:", bad, file=sys.stderr)
        return 2
    report = ROOT / "report" / "main.pdf"
    slides = ROOT / "presentation" / "DFL_presentation.pptx"
    guide = ROOT / "DEMO_GUIDE.md"
    missing = [str(p.relative_to(ROOT)) for p in (report, slides, guide) if not p.exists()]
    if missing:
        print("missing deliverables:", missing, file=sys.stderr)
        return 2

    out = Path(a.out)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr(f"{TOP}/SUBMISSION.md", SUBMISSION_MD)
        z.write(report, f"{TOP}/Report_DFL.pdf")
        z.write(slides, f"{TOP}/Presentation_DFL.pptx")
        z.write(guide, f"{TOP}/DEMO_GUIDE.md")
        for f in files:
            z.write(ROOT / f, f"{TOP}/source/{f}")
    size = out.stat().st_size / 1e6
    print(f"wrote {out} ({size:.1f} MB, {len(files)} source files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
