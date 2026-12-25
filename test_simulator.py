"""The fixed exits and the average payouts."""

import math
import random
from statistics import fmean

import numpy as np
import pytest

from deal import MILLION, SETTINGS, deal_from_positions
from exits import fixed_exits
from payout import split_exit
from simulator import average_payouts, split_many_exits
from test_payout import random_deals

EXITS = fixed_exits()


def test_exits_are_fixed_and_have_the_right_shape():
    assert len(EXITS) == 10_000
    assert np.array_equal(EXITS, fixed_exits())
    assert np.all(np.diff(EXITS) >= 0)
    assert np.mean(EXITS == 0) == pytest.approx(0.64 * 0.62)
    assert np.mean(EXITS < 2 * MILLION) == pytest.approx(0.64)
    assert np.mean(EXITS > 200 * MILLION) == pytest.approx(0.02)
    assert EXITS.max() < 5_000 * MILLION


def test_average_exit_matches_the_formula():
    """Work out the true average with calculus instead of the list of exits."""

    def average_between(low, high):  # when smaller exits are more likely (log-uniform)
        return (high - low) / math.log(high / low)

    r = 200 / 5000
    top = 200 * 1.3 / 0.3 * (1 - r**0.3) / (1 - r**1.3)  # power law cut off at $5B
    true_average = (
        0.64 * 0.38 * 1  # losing companies that sell for something average $1M
        + 0.18 * average_between(2, 30)
        + 0.06 * average_between(30, 50)
        + 0.07 * average_between(50, 100)
        + 0.03 * average_between(100, 200)
        + 0.02 * top
    )
    assert EXITS.mean() / MILLION == pytest.approx(true_average, rel=0.001)


def test_fast_version_matches_the_readable_version():
    """100 random deals x 10,000 exits = 1 million payout splits."""
    for deal in random_deals(100, seed=2):
        readable = [split_exit(deal, x) for x in EXITS.tolist()]
        fast = np.array(split_many_exits(deal, EXITS))
        np.testing.assert_allclose(fast, np.array(readable).T, rtol=1e-9, atol=0.01)
        assert average_payouts(deal, EXITS) == pytest.approx(
            [fmean(column) for column in zip(*readable)], abs=0.01
        )


def test_average_payouts_add_up_to_the_average_exit():
    for deal in random_deals(2_000, seed=3):
        assert sum(average_payouts(deal, EXITS)) == pytest.approx(EXITS.mean(), rel=1e-12)


@pytest.mark.parametrize(
    "term, direction",
    [("pre_money", -1), ("preference", 1), ("extra_participation_cap", 1), ("dividend", 1)],
)
def test_a_better_term_never_lowers_the_investors_average(term, direction):
    """Moving one of the four changeable terms the investor's way can't hurt them."""
    rng = random.Random(4)
    index = list(SETTINGS).index(term)
    for _ in range(500):
        positions = [rng.randrange(10) for _ in SETTINGS]
        positions[index] = rng.randrange(1, 10) if direction == -1 else rng.randrange(9)
        better = list(positions)
        better[index] += direction
        before = average_payouts(deal_from_positions(positions), EXITS).investor
        after = average_payouts(deal_from_positions(better), EXITS).investor
        assert after >= before - 0.01


def test_years_change_nothing_without_a_dividend():
    """This is why Phase 2 has to watch for hidden twins."""
    no_dividend = [4, 3, 2, 5, 0, 0, 6, 4]
    results = {
        average_payouts(deal_from_positions([*no_dividend[:5], year, *no_dividend[6:]]), EXITS)
        for year in range(10)
    }
    assert len(results) == 1
