"""
make_submission.py: build the single ZIP for submission.

    python make_submission.py --report path/to/report.pdf
    python make_submission.py                      # code + results only (draft)

The ZIP holds the code, tests, the app, the saved results and figures, the
DE440s CSVs the code reads, and the report (copied in as report.pdf).
It leaves out the virtual environment, caches, local tool settings and the
raw SPICE kernels (data/kernels/, only needed to regenerate the CSVs).
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"

INCLUDE = [
    "*.py", "README.md", "requirements.txt", ".streamlit/config.toml",
    "tests/*.py",
    "results/*", "figures/**/*.png",
    "data/README.md", "data/convert_all.py", "data/csv_output/**/*",
]
EXCLUDE_PARTS = {"__pycache__", ".venv", ".claude", ".pytest_cache", ".git", "dist", ".DS_Store"}


def collect() -> list[Path]:
    files: set[Path] = set()
    for pattern in INCLUDE:
        for p in ROOT.glob(pattern):
            if p.is_file() and not (set(p.relative_to(ROOT).parts) & EXCLUDE_PARTS):
                files.add(p)
    return sorted(files)


def main():
    ap = argparse.ArgumentParser(description="Build the submission ZIP.")
    ap.add_argument("--report", type=Path, help="the final report (PDF), stored as report.pdf")
    ap.add_argument("--name", default="Optimization_Project_submission",
                    help="ZIP name and its top-level folder")
    args = ap.parse_args()

    if args.report is not None and not args.report.is_file():
        raise SystemExit(f"report not found: {args.report}")
    if args.report is None:
        print("note: no --report given, building a draft without the report")

    DIST.mkdir(exist_ok=True)
    out = DIST / f"{args.name}.zip"
    files = collect()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for f in files:
            zf.write(f, f"{args.name}/{f.relative_to(ROOT).as_posix()}")
        if args.report is not None:
            zf.write(args.report, f"{args.name}/report{args.report.suffix.lower()}")

    raw = sum(f.stat().st_size for f in files) + (args.report.stat().st_size if args.report else 0)
    print(f"wrote {out.relative_to(ROOT)}: {len(files) + bool(args.report)} files, "
          f"{raw / 1e6:.1f} MB -> {out.stat().st_size / 1e6:.1f} MB zipped")


if __name__ == "__main__":
    main()
