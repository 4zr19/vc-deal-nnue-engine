"""How big are the network's misses when it picks the wrong change?

A miss is the average payout the investor loses because the network didn't pick
the best change. Its percent compares it with the investor's exact average payout
before any change. Only wrong picks count here, so this differs from "given up" in
evaluate.py, where every right pick counts as $0.

This describes the network that was already chosen. It changes no other results.

    python misses.py    measure the 50,000 random test deals and save the numbers
"""

import json

import numpy as np

from dataset import load_set
from evaluate import FOLDER, investor_after_changes, judge_picks
from fast_network import BEST_NETWORK
from fast_simulator import FastSimulator
from models import active_inputs, load_model, predict

MISSES = FOLDER / "models" / "miss_results.json"


def miss_sizes(picks, truth, payout_now):
    """Every wrong pick's miss, in dollars and as a percent of the payout now."""
    right, given_up = judge_picks(picks, truth)
    dollars = given_up[~right]
    return dollars, 100 * dollars / payout_now[~right]


def measure_misses():
    positions = load_set("random_test", allow_test=True)[0].astype(np.int64)
    simulator, model = FastSimulator(), load_model(BEST_NETWORK)
    truth = investor_after_changes(simulator.score_many, positions)
    estimates = investor_after_changes(lambda deals: predict(model, active_inputs(deals)), positions)
    can_move = np.isfinite(truth).any(axis=1)
    payout_now = simulator.score_many(positions[can_move])[:, 0]
    dollars, percents = miss_sizes(estimates[can_move].argmax(axis=1), truth[can_move], payout_now)
    return {
        "deals": int(can_move.sum()),
        "wrong_picks": len(dollars),
        "typical_dollars": float(np.median(dollars)),
        "typical_percent": float(np.median(percents)),
        "average_dollars": float(dollars.mean()),
        "average_percent": float(percents.mean()),
        "largest_dollars": float(dollars.max()),
        "largest_percent": float(percents.max()),
    }


if __name__ == "__main__":
    MISSES.write_text(json.dumps(measure_misses(), indent=1) + "\n", newline="\n")
    print(MISSES.read_text())
