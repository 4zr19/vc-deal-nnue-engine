"""Payout rules, checked against examples worked out by hand."""

import random

import numpy as np
import pytest

from deal import MILLION, NO_LIMIT, SETTINGS, Deal, deal_from_positions
from payout import split_exit
from simulator import split_many_exits

LATER_ROUND = dict(dividend=0.05, years=4, dilution=0.5, owed_first=3 * MILLION)

# All use $2M at $8M pre-money and a 1x preference. Amounts are in $M:
# exit, other terms, investor, founders, later investors
HAND_WORKED = [
    pytest.param(1, {}, 1, 0, 0, id="exit below the preference"),
    pytest.param(5, {}, 2, 3, 0, id="keeps the preference"),
    pytest.param(50, {}, 10, 40, 0, id="converts"),
    pytest.param(12, dict(extra_participation_cap=NO_LIMIT), 4, 8, 0, id="no-limit participation"),
    pytest.param(17, dict(extra_participation_cap=1), 4, 13, 0, id="extra participation cap binds"),
    pytest.param(
        15.4, dict(extra_participation_cap=NO_LIMIT, **LATER_ROUND), 3.4, 4, 8, id="everything at once"
    ),
    pytest.param(2, dict(owed_first=3 * MILLION), 0, 0, 2, id="exit below what is owed first"),
    pytest.param(4, dict(owed_first=3 * MILLION), 1, 0, 3, id="partly paid preference"),
    pytest.param(53, LATER_ROUND, 5, 20, 28, id="converts after a later round"),
]


def random_deals(count, seed=0):
    rng = random.Random(seed)
    return [deal_from_positions([rng.randrange(10) for _ in SETTINGS]) for _ in range(count)]


@pytest.mark.parametrize("exit_value, terms, investor, founders, later", HAND_WORKED)
def test_hand_worked_examples(exit_value, terms, investor, founders, later):
    deal = Deal(investment=2 * MILLION, pre_money=8 * MILLION, preference=1, **terms)
    expected = [x * MILLION for x in (investor, founders, later)]
    assert sum(expected) == pytest.approx(exit_value * MILLION)  # the example itself adds up

    assert split_exit(deal, exit_value * MILLION) == pytest.approx(expected, abs=0.01)

    fast = split_many_exits(deal, np.array([exit_value * MILLION]))
    assert [x[0] for x in fast] == pytest.approx(expected, abs=0.01)


def test_payouts_add_up_to_the_exit_and_are_never_negative():
    rng = random.Random(1)
    for deal in random_deals(20_000):
        exit_value = 10 ** rng.uniform(4, 9.7)  # $10,000 to $5B
        payouts = split_exit(deal, exit_value)
        assert sum(payouts) == pytest.approx(exit_value, rel=1e-12)
        assert min(payouts) >= -1e-6 * exit_value


def test_negative_exit_is_rejected():
    with pytest.raises(ValueError):
        split_exit(Deal(), -1)


def test_there_are_8_inputs_with_10_settings_in_rising_order():
    assert len(SETTINGS) == 8
    for values in SETTINGS.values():
        assert len(set(values)) == 10
        assert list(values) == sorted(values)
