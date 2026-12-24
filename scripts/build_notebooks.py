"""Build the chapter notebooks from their plain-text sources (and optionally run them).

Sources live in notebooks/src/*.py in jupytext's "percent" format:

    # %% [markdown]
    # # A heading
    # Some *markdown*.
    # %%
    print("a code cell")

Usage:
    python scripts/build_notebooks.py                 # build every notebook, no outputs
    python scripts/build_notebooks.py --execute       # build and run them (outputs stored in the .ipynb)
    python scripts/build_notebooks.py --only 03 04    # only notebooks whose name starts with 03 or 04
    python scripts/build_notebooks.py --execute --quick   # fast smoke run (LLMFS_QUICK=1: tiny trainings)
"""
from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "src"
OUT = ROOT / "notebooks"


def parse(text: str) -> list:
    cells, kind, buf = [], None, []

    def flush():
        body = "\n".join(buf).strip("\n")
        if kind == "markdown":
            lines = [ln[2:] if ln.startswith("# ") else ln[1:] if ln.startswith("#") else ln for ln in body.split("\n")]
            cells.append(new_markdown_cell("\n".join(lines)))
        elif kind == "code" and body.strip():
            cells.append(new_code_cell(body))

    for line in text.split("\n"):
        marker = re.match(r"^# %%(.*)$", line)
        if marker:
            flush()
            buf = []
            kind = "markdown" if "[markdown]" in marker.group(1) else "code"
        else:
            buf.append(line)
    flush()
    return cells


def build(src: Path, execute: bool) -> tuple[Path, bool]:
    """Write notebooks/<name>.ipynb. If a cell fails, the notebook is still written (with the error
    in that cell's output) so it can be inspected, and ok=False is returned."""
    nb = new_notebook(cells=parse(src.read_text(encoding="utf-8")))
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    ok = True
    if execute:
        from nbclient import NotebookClient
        from nbclient.exceptions import CellExecutionError
        start = time.time()
        try:
            NotebookClient(nb, timeout=None, kernel_name="python3",
                           resources={"metadata": {"path": str(OUT)}}).execute()
            print(f"  executed in {time.time() - start:.0f} s", flush=True)
        except CellExecutionError as err:
            ok = False
            last_lines = [ln for ln in str(err).splitlines() if ln.strip()][-3:]
            print(f"  FAILED after {time.time() - start:.0f} s:", *last_lines, sep="\n    ", flush=True)
    path = OUT / f"{src.stem}.ipynb"
    nbformat.write(nb, path)
    return path, ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--quick", action="store_true", help="set LLMFS_QUICK=1 for the kernels")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    if args.quick:
        os.environ["LLMFS_QUICK"] = "1"
    failed = []
    for src in sorted(SRC.glob("*.py")):
        if args.only and not any(src.stem.startswith(prefix) for prefix in args.only):
            continue
        print(src.stem, flush=True)
        path, ok = build(src, args.execute)
        print("  wrote", path.relative_to(ROOT), flush=True)
        if not ok:
            failed.append(src.stem)
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
