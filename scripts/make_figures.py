"""Draw every figure and GIF in figures/ from scratch.

    python scripts/make_figures.py              # everything (~1-2 minutes on a laptop CPU)
    python scripts/make_figures.py ch3 roadmap  # only figures whose function name contains a filter

All numbers in the figures are computed live by the llm_from_scratch package, so the pictures
always agree with the code. The GPT-2 generation GIF needs the pretrained weights
(downloaded once by `llm_from_scratch.gpt2_weights.download_gpt2_weights()`).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figs_build  # noqa: E402,F401  (registers figures)
import figs_train  # noqa: E402,F401
from figlib import FIGURES, setup  # noqa: E402


def main(filters: list[str]) -> None:
    setup()
    start = time.time()
    for name, draw in FIGURES.items():
        if filters and not any(f in name for f in filters):
            continue
        print(name)
        draw()
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
