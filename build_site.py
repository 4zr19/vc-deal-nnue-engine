"""Save everything the website needs in docs/site_data.json.

Run it again if the network or the saved results change:  python build_site.py
"""

import base64
import json
import math
from pathlib import Path

import numpy as np

from deal import SETTINGS
from exits import fixed_exits
from fast_network import BEST_NETWORK
from models import AVERAGE_EXIT, load_model

FOLDER = Path(__file__).parent
SITE_DATA = FOLDER / "docs" / "site_data.json"
SHOWN_MODELS = ("one_line_rule", "linear", "small_run2", "nnue_run1")


def pack(array, kind):
    """Numbers as compact text. '<f4' keeps 32-bit numbers and '<f8' 64-bit ones."""
    return base64.b64encode(np.asarray(array).astype(kind).tobytes()).decode()


def site_data():
    weights = load_model(BEST_NETWORK).state_dict()
    results = json.loads((FOLDER / "models" / "test_results.json").read_text())
    for summary in results.values():
        summary["models"] = {name: summary["models"][name] for name in SHOWN_MODELS}
    return {
        # JSON has no infinity, so "no limit" is saved as null.
        "settings": {
            name: [None if math.isinf(value) else value for value in values]
            for name, values in SETTINGS.items()
        },
        "average_exit": AVERAGE_EXIT,
        "exits": pack(np.sort(fixed_exits()), "<f8"),
        "weights": {name: pack(value.numpy(), "<f4") for name, value in weights.items()},
        "results": results,
        "misses": json.loads((FOLDER / "models" / "miss_results.json").read_text()),
        "speed": json.loads((FOLDER / "models" / "speed_results.json").read_text()),
    }


if __name__ == "__main__":
    SITE_DATA.write_text(json.dumps(site_data()) + "\n", newline="\n")
    print(f"Saved {SITE_DATA.name}: {SITE_DATA.stat().st_size / 1000:,.0f} KB")
