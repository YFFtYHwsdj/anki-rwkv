"""Offline text and associative-memory experiments. Run from the repository root."""

from pathlib import Path

PILOT = Path("artifacts/text-pilot")
FOLDS = (2, 3, 4)
SEEDS = (2041, 2042, 2043)
KARL = PILOT / "karl-ng01"
FIRST = PILOT / "ad40"
