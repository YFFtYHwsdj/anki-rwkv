"""Pinned paths shared by the training, reference and reserve panels."""

from pathlib import Path

PILOT = Path("artifacts/text-pilot")
FOLDS = (2, 3, 4)
SEEDS = (2041, 2042, 2043)
KARL = PILOT / "karl-ng01"
FIRST = PILOT / "ad40"
