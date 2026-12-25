"""Load the saved deal sets.

Each set has:
    positions  one row per deal, 8 numbers from 0 to 9 (see deal.py)
    payouts    average investor, founder and later-investor payouts, in dollars
"""

from pathlib import Path

import numpy as np

DATA_FOLDER = Path(__file__).parent / "data"
SET_NAMES = (
    "random_train",
    "random_validation",
    "random_test",
    "typical_validation",
    "typical_test",
)


def load_set(name, allow_test=False, folder=DATA_FOLDER):
    """Return (positions, payouts). Test sets are locked until Phase 5."""
    if name not in SET_NAMES:
        raise ValueError(f"Unknown set: {name}")
    if name.endswith("_test") and not allow_test:
        raise PermissionError(f"{name} is locked until Phase 5.")
    with np.load(Path(folder) / f"{name}.npz") as saved:
        return saved["positions"], saved["payouts"]
