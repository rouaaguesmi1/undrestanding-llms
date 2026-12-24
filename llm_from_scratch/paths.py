"""Where files live, plus two tiny helpers (downloads and device selection).

* Small text datasets (KB to a few MB) go to ``<repo>/data``.
* Big files (GPT-2 weights: 0.5-6.4 GB, training checkpoints: ~0.6 GB) go to a cache
  folder *outside* the repository (``~/.cache/llm_from_scratch``), so they never end up in
  git or in a synced folder such as OneDrive or Dropbox.

Override the locations with the environment variables ``LLMFS_DATA`` and ``LLMFS_CACHE``,
and force a device with ``LLMFS_DEVICE`` (for example ``cpu``, ``cuda`` or ``mps``).
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("LLMFS_DATA", REPO_ROOT / "data"))
CACHE_DIR = Path(os.environ.get("LLMFS_CACHE", Path.home() / ".cache" / "llm_from_scratch"))
FIGURES_DIR = REPO_ROOT / "figures"


def get_device(verbose: bool = False) -> torch.device:
    """CUDA if available, else CPU. Set LLMFS_DEVICE=mps to use an Apple-silicon GPU.

    The book defaults to CUDA-or-CPU too; MPS works but can give slightly different numbers.
    """
    name = os.environ.get("LLMFS_DEVICE")
    if name is None:
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if verbose:
        print("Using device:", device)
    return device


def download_file(url: str, destination: Path | str, backup_urls: tuple[str, ...] = (),
                  quiet: bool = False) -> Path:
    """Download ``url`` to ``destination`` (skipped if the file already exists).

    Streams to a ``.part`` file first, so an interrupted download never leaves a
    half-written file behind. Tries ``backup_urls`` in order if the main URL fails.
    """
    destination = Path(destination)
    if destination.exists() and destination.stat().st_size > 0:
        if not quiet:
            print(f"{destination.name} already exists, skipping download.")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)

    last_error = None
    for candidate in (url, *backup_urls):
        tmp = destination.with_name(destination.name + ".part")
        try:
            request = urllib.request.Request(candidate, headers={"User-Agent": "llm-from-scratch-study"})
            with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
                total = int(response.headers.get("Content-Length") or 0)
                progress = _progress_bar(total, destination.name, quiet)
                while chunk := response.read(1 << 20):
                    out.write(chunk)
                    progress.update(len(chunk))
                progress.close()
            os.replace(tmp, destination)
            return destination
        except Exception as error:  # network problems: try the next URL
            last_error = error
            if tmp.exists():
                tmp.unlink()
            if not quiet:
                print(f"Download from {candidate} failed ({error}); trying next source...")
    raise RuntimeError(f"Could not download {destination.name}: {last_error}")


class _NoProgress:
    def update(self, n):  # noqa: D401 - trivial
        pass

    def close(self):
        pass


def _progress_bar(total: int, desc: str, quiet: bool):
    if quiet or total < (5 << 20):  # no bar for small files
        return _NoProgress()
    try:
        from tqdm.auto import tqdm
        return tqdm(total=total, unit="B", unit_scale=True, desc=desc)
    except ImportError:
        return _NoProgress()
