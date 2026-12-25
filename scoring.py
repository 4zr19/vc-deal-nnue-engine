"""Measure how far a model's estimates are from the simulator, in dollars."""

import numpy as np

from models import active_inputs, predict
from twins import twin_keys

CLEARLY_WORSE = 1.5  # typical error divided by random error, set before training


def average_error(estimates, payouts):
    """Average distance from the truth, for the investor and for the founders."""
    return np.abs(estimates[:, :2] - payouts[:, :2]).mean(axis=0)


def one_value_per_deal(values, positions):
    """Average the values inside each group of twins, so each different deal counts once.

    A network can give twins slightly different estimates, so averaging is fairer
    than picking one twin.
    """
    _, group, size = np.unique(twin_keys(positions), return_inverse=True, return_counts=True)
    totals = np.zeros((len(size), *values.shape[1:]))
    np.add.at(totals, group, values)
    return totals / size.reshape(-1, *[1] * (values.ndim - 1))


def average_error_each_once(estimates, payouts, positions):
    """Average error when each truly different deal counts once."""
    errors = np.abs(estimates[:, :2] - payouts[:, :2])
    return one_value_per_deal(errors, positions).mean(axis=0)


def validation_errors(model, random_set, typical_set, device="cpu"):
    """Return the three validation scores, each as [investor, founders] in dollars."""
    results = {}
    for name, (positions, payouts) in (("random", random_set), ("typical", typical_set)):
        estimates = predict(model, active_inputs(positions).to(device))
        results[name] = average_error(estimates, payouts).tolist()
    results["typical_each_once"] = average_error_each_once(estimates, payouts, positions).tolist()
    return results


def worst_ratio(errors):
    """Largest typical error divided by random error, over all four comparisons."""
    return max(
        typical / random
        for name in ("typical", "typical_each_once")
        for typical, random in zip(errors[name], errors["random"])
    )
