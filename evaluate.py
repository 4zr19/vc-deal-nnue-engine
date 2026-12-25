"""Measure the models on deals they were not trained on.

    python evaluate.py          measure on validation deals
    python evaluate.py --test   open the test sets, once, and save the results

The measuring rules were fixed in PLAN.md before the test sets were opened.
"""

import json
import sys
from pathlib import Path

import numpy as np

from dataset import load_set
from fast_simulator import FastSimulator
from models import active_inputs, load_model, predict
from scoring import one_value_per_deal
from twins import twin_keys

FOLDER = Path(__file__).parent
RESULTS = FOLDER / "models" / "test_results.json"
MAIN_MODELS = ("linear", "small_run2", "nnue_run1")
OTHER_RUNS = ("small_run1", "small_run3", "nnue_run2", "nnue_run3")

# The changes the investor may ask for, in the order the one-line rule tries them.
CHANGES = (("pre_money", 1, -1), ("preference", 2, 1), ("extra_participation_cap", 3, 1), ("dividend", 4, 1))
ONE_CENT = 0.01


def worst_one_percent(errors):
    """Average of the largest 1% of errors, for each column."""
    count = max(1, round(len(errors) / 100))
    return np.sort(errors, axis=0)[-count:].mean(axis=0)


def changed_deals(positions):
    """Every deal after each of the 4 changes, and whether each change is possible."""
    positions = np.asarray(positions).astype(np.int64)
    after = np.repeat(positions[:, None, :], len(CHANGES), axis=1)
    for i, (_, term, step) in enumerate(CHANGES):
        after[:, i, term] += step
    return after, ((after >= 0) & (after <= 9)).all(axis=2)


def investor_after_changes(score_many, positions):
    """Investor's average payout after each change. Impossible changes get -infinity."""
    after, possible = changed_deals(positions)
    payouts = np.full(possible.shape, -np.inf)
    payouts[possible] = score_many(after[possible])[:, 0]
    return payouts


def judge_picks(picks, truth):
    """Return (is each pick right?, dollars given up by each pick)."""
    best = truth.max(axis=1)
    picked = truth[np.arange(len(truth)), picks]
    return picked >= best - ONE_CENT, best - picked


def measure_set(models, positions, payouts, training_numbers, each_once):
    """Measure every model on one set of deals."""

    def combine(values):
        return one_value_per_deal(values, positions) if each_once else values

    simulator = FastSimulator()
    truth = investor_after_changes(simulator.score_many, positions)
    after, possible = changed_deals(positions)
    can_move = possible.any(axis=1)
    rule = possible.argmax(axis=1)  # the first change that is possible
    rule_right, rule_cost = judge_picks(rule[can_move], truth[can_move])
    hard = ~rule_right

    def best_change(picks):
        right, cost = judge_picks(picks[can_move], truth[can_move])
        moved = positions[can_move]
        if each_once:
            right_rate = one_value_per_deal(right.astype(float), moved).mean()
            cost = one_value_per_deal(cost, moved)
            hard_rate = one_value_per_deal(right[hard].astype(float), moved[hard]).mean() if hard.any() else None
        else:
            right_rate, hard_rate = right.mean(), right[hard].mean() if hard.any() else None
        return {
            "right": 100 * float(right_rate),
            "right_on_hard": None if hard_rate is None else 100 * float(hard_rate),
            "given_up": float(cost.mean()),
        }

    numbers = after[possible] @ 10 ** np.arange(8)
    summary = {
        "deals": len(positions),
        "truly_different": len(np.unique(twin_keys(positions))),
        "no_possible_move": int((~can_move).sum()),
        "hard_deals": int(hard.sum()),
        "changed_deals": int(possible.sum()),
        "changed_deals_in_training": int(np.isin(numbers, training_numbers).sum()),
        "models": {"one_line_rule": best_change(rule)},
    }
    for name, model in models.items():

        def score_many(deals):
            return predict(model, active_inputs(deals))

        errors = combine(np.abs(score_many(positions) - payouts)[:, :2])
        summary["models"][name] = {
            "average_error": errors.mean(axis=0).tolist(),
            "worst_one_percent": worst_one_percent(errors).tolist(),
            **best_change(investor_after_changes(score_many, positions).argmax(axis=1)),
        }
    return summary


def measure(which):
    """which is 'validation' or 'test'."""
    models = {name: load_model(FOLDER / "models" / f"{name}.pt") for name in MAIN_MODELS + OTHER_RUNS}
    training_numbers = load_set("random_train")[0].astype(np.int64) @ 10 ** np.arange(8)
    unlock = which == "test"
    random_set = load_set(f"random_{which}", allow_test=unlock)
    typical_set = load_set(f"typical_{which}", allow_test=unlock)
    return {
        "Random deals": measure_set(models, *random_set, training_numbers, each_once=False),
        "Typical deals, counting repeats": measure_set(models, *typical_set, training_numbers, each_once=False),
        "Typical deals, each different deal once": measure_set(models, *typical_set, training_numbers, each_once=True),
    }


def print_results(results):
    for title, summary in results.items():
        print(f"\n=== {title} ===")
        print(
            f"{summary['deals']:,} deals, {summary['truly_different']:,} truly different. "
            f"No possible move: {summary['no_possible_move']}. Hard deals: {summary['hard_deals']:,}.\n"
            f"Changed deals that were in training: {summary['changed_deals_in_training']:,} "
            f"of {summary['changed_deals']:,}."
        )
        print(f"{'':<15}{'Average error $':>21}{'Worst 1% $':>25}{'Best change':>13}{'Hard only':>11}{'Given up $':>12}")
        print(f"{'':<15}{'investor / founders':>21}{'investor / founders':>25}{'% right':>13}{'% right':>11}{'average':>12}")
        for name, m in summary["models"].items():
            pairs = [
                f"{m[key][0]:,.0f} / {m[key][1]:,.0f}" if key in m else "-"
                for key in ("average_error", "worst_one_percent")
            ]
            hard = "-" if m["right_on_hard"] is None else f"{m['right_on_hard']:.1f}"
            print(f"{name:<15}{pairs[0]:>21}{pairs[1]:>25}{m['right']:>13.1f}{hard:>11}{m['given_up']:>12,.0f}")


def main():
    if "--test" not in sys.argv:
        print("Measuring on VALIDATION deals. The test sets stay locked.")
        print_results(measure("validation"))
        return
    if RESULTS.exists():
        print("The test sets were already opened. These are the saved results.")
    else:
        print("Opening the test sets for the first and only time.")
        RESULTS.write_text(json.dumps(measure("test"), indent=1))
    print_results(json.loads(RESULTS.read_text()))


if __name__ == "__main__":
    main()
