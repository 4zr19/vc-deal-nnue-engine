"""Fast first-layer updates must match a full recalculation."""

import numpy as np
import pytest

from deal import SETTINGS
from exits import fixed_exits
from fast_network import BEST_NETWORK, FastNetwork, update_total
from models import active_inputs, load_model, predict

TINY = 10  # dollars
TERMS = list(SETTINGS)


def random_deals(count, seed):
    return np.random.default_rng(seed).integers(0, 10, (count, 8)).tolist()


def random_changes(count, seed):
    """Random changes, as (term, new setting)."""
    rng = np.random.default_rng(seed)
    return [(TERMS[t], int(s)) for t, s in zip(rng.integers(0, 8, count), rng.integers(0, 10, count))]


def full_recalculation(positions):
    """Payouts from a new network that has never used a fast update."""
    network = FastNetwork()
    network.set_deal(positions)
    return network.estimate()


def test_hand_worked_example():
    total = update_total(np.array([10, 4]), old_row=np.array([3, 1]), new_row=np.array([2, 5]))
    assert total.tolist() == [9, 8]


def test_numpy_version_matches_the_pytorch_network():
    deals = random_deals(2_000, seed=0)
    pytorch = predict(load_model(BEST_NETWORK), active_inputs(deals))
    network = FastNetwork()
    for deal, expected in zip(deals, pytorch):
        network.set_deal(deal)
        assert network.estimate() == pytest.approx(expected, abs=TINY)


def test_every_single_change_matches_a_full_recalculation():
    """200 deals x 8 terms x 9 other settings = 14,400 changes."""
    fast, full = FastNetwork(), FastNetwork()
    checked, moved = 0, 0
    for deal in random_deals(200, seed=1):
        fast.set_deal(deal)
        before = fast.estimate()
        for number, term in enumerate(TERMS):
            for setting in set(range(10)) - {deal[number]}:
                fast.set_deal(deal)
                fast.change(term, setting)
                changed = [*deal]
                changed[number] = setting
                full.set_deal(changed)
                assert fast.estimate() == pytest.approx(full.estimate(), abs=TINY)
                checked += 1
                moved += abs(fast.estimate().investor - before.investor) > 10 * TINY
    assert checked == 14_400
    assert moved > 10_000  # the changes really do something


@pytest.mark.parametrize("count, recalculations", [(999, 0), (2_500, 2)])
def test_many_changes_in_a_row_match_a_full_recalculation(count, recalculations):
    network = FastNetwork()
    deal = random_deals(1, seed=2)[0]
    network.set_deal(deal)
    already = network.recalculations
    for step, (term, setting) in enumerate(random_changes(count, seed=3), start=1):
        network.change(term, setting)
        deal[TERMS.index(term)] = setting
        if step % 100 == 99:  # 999 is the longest chain before recalculating
            assert network.estimate() == pytest.approx(full_recalculation(deal), abs=TINY)
    assert network.positions == deal
    assert network.recalculations - already == recalculations


def test_changing_a_term_and_changing_it_back():
    network = FastNetwork()
    for deal in random_deals(200, seed=4):
        network.set_deal(deal)
        before = network.estimate()
        for number, term in enumerate(TERMS):
            network.change(term, (deal[number] + 5) % 10)
            network.change(term, deal[number])
        assert network.positions == deal
        assert network.estimate() == pytest.approx(before, abs=TINY)


def test_trying_a_change_gives_the_same_answer_but_keeps_the_deal():
    network, other = FastNetwork(), FastNetwork()
    for deal, (term, setting) in zip(random_deals(200, seed=5), random_changes(200, seed=6)):
        network.set_deal(deal)
        before, total = network.estimate(), network.total.copy()
        tried = network.try_change(term, setting)
        assert network.positions == deal
        assert np.array_equal(network.total, total)
        assert network.estimate() == before

        other.set_deal(deal)
        other.change(term, setting)
        assert tried == other.estimate()


def test_a_fast_update_uses_only_the_old_and_new_rows():
    """Spoil every other row. A hidden full recalculation would then fail."""
    network = FastNetwork()
    deal = [4, 3, 2, 0, 0, 4, 0, 0]
    network.set_deal(deal)
    dividend = TERMS.index("dividend")
    spoiled = np.full_like(network.rows, np.nan)
    spoiled[dividend, [0, 5]] = network.rows[dividend, [0, 5]]
    network.rows = spoiled
    network.start = np.full_like(network.start, np.nan)

    network.change("dividend", 5)
    deal[dividend] = 5
    assert network.estimate() == pytest.approx(full_recalculation(deal), abs=TINY)


def test_payouts_still_add_up_to_the_average_exit():
    network = FastNetwork()
    network.set_deal(random_deals(1, seed=7)[0])
    average_exit = fixed_exits().mean()
    for term, setting in random_changes(500, seed=8):
        network.change(term, setting)
        assert sum(network.estimate()) == pytest.approx(average_exit, rel=1e-12)


def test_bad_settings_are_rejected():
    network = FastNetwork()
    with pytest.raises(ValueError):
        network.set_deal([0] * 7)
    with pytest.raises(ValueError):
        network.set_deal([0] * 7 + [10])
    network.set_deal([0] * 8)
    for setting in (-1, 10):
        with pytest.raises(ValueError):
            network.change("dividend", setting)
