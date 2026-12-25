"""The saved deal sets. Run build_data.py first.

These tests open the test sets only to check that they are built correctly.
"""

from itertools import combinations

import numpy as np
import pytest

import build_data
from build_data import pick_all_deals, score_all, score_deals
from dataset import DATA_FOLDER, SET_NAMES, load_set
from deal import deal_from_positions
from exits import fixed_exits
from simulator import average_payouts
from twins import twin_keys
from typical_deals import (
    all_typical_deals,
    largest_gap,
    percentages,
    split_into_two_halves,
)

SIZES = dict(zip(SET_NAMES, (400_000, 50_000, 50_000, 2_000, 2_000)))


@pytest.fixture(scope="module")
def saved():
    if not all((DATA_FOLDER / f"{name}.npz").exists() for name in SET_NAMES):
        pytest.fail("Run build_data.py first.")
    return {name: load_set(name, allow_test=True) for name in SET_NAMES}


@pytest.fixture(scope="module")
def rebuilt():
    return pick_all_deals()[0]


def deal_numbers(positions):
    return positions.astype(np.int64) @ 10 ** np.arange(8)


# --- The sets ---


def test_sets_have_exactly_the_right_sizes(saved):
    for name, (positions, payouts) in saved.items():
        assert positions.shape == (SIZES[name], 8)
        assert payouts.shape == (SIZES[name], 3)
        assert positions.max() <= 9


def test_all_500_000_random_deals_are_different(saved):
    numbers = np.concatenate([deal_numbers(saved[n][0]) for n in SET_NAMES if n.startswith("random")])
    assert len(np.unique(numbers)) == 500_000


@pytest.mark.parametrize("first, second", list(combinations(SET_NAMES, 2)))
def test_no_two_sets_share_a_deal_or_a_hidden_twin(saved, first, second):
    a, b = saved[first][0], saved[second][0]
    assert not np.isin(deal_numbers(a), deal_numbers(b)).any()
    assert not np.isin(twin_keys(a), twin_keys(b)).any()


def test_same_seed_picks_the_same_deals(saved, rebuilt):
    for name in SET_NAMES:
        assert np.array_equal(saved[name][0], rebuilt[name])


# --- The payouts ---


def test_payouts_add_up_to_the_average_exit(saved):
    average_exit = fixed_exits().mean()
    for _, payouts in saved.values():
        assert payouts.sum(axis=1) == pytest.approx(average_exit, rel=1e-9)
        assert payouts.min() >= -0.01


def test_a_sample_of_every_set_matches_when_scored_again(saved):
    rng = np.random.default_rng(0)
    for positions, payouts in saved.values():
        sample = rng.choice(len(positions), 500, replace=False)
        np.testing.assert_allclose(score_deals(positions[sample]), payouts[sample], rtol=0, atol=0.01)


# --- Hidden twins ---


@pytest.mark.parametrize(
    "deal_a, deal_b",
    [
        # 1.25x preference = 1x preference plus a 5% dividend for 5 years
        ([4, 3, 3, 0, 0, 4, 0, 0], [4, 3, 2, 0, 5, 4, 0, 0]),
        # $1M at $5M with 2x terms = $2M at $10M with 1x terms
        ([2, 0, 6, 6, 0, 4, 0, 0], [4, 4, 2, 4, 0, 4, 0, 0]),
        # without a dividend, years change nothing
        ([4, 3, 2, 0, 0, 0, 0, 0], [4, 3, 2, 0, 0, 9, 0, 0]),
    ],
)
def test_known_twins_are_found_and_pay_the_same(deal_a, deal_b):
    key_a, key_b = twin_keys([deal_a, deal_b])
    assert key_a == key_b
    exits = fixed_exits()
    a, b = (average_payouts(deal_from_positions(d), exits) for d in (deal_a, deal_b))
    assert a == pytest.approx(b, abs=0.01)


def test_twins_and_only_twins_pay_the_same(saved):
    """Compare every pair of deals with nearly equal payouts, across all sets."""
    keys = np.concatenate([twin_keys(p) for p, _ in saved.values()])
    payouts = np.concatenate([p for _, p in saved.values()])

    # Twins pay the same: compare each deal with the next one in its group.
    order = np.argsort(keys, kind="stable")
    twins = keys[order][1:] == keys[order][:-1]
    gaps = np.abs(np.diff(payouts[order], axis=0)).max(axis=1)
    assert twins.sum() > 10_000
    assert gaps[twins].max() < 0.01

    # Only twins pay the same: sort by payout, so equal deals end up side by side.
    order = np.lexsort(np.round(payouts, 2).T)
    same_payouts = np.abs(np.diff(payouts[order], axis=0)).max(axis=1) < 0.001
    assert same_payouts.sum() > 10_000
    assert (keys[order][1:] == keys[order][:-1])[same_payouts].all()


# --- Typical deals ---

APPROVED = {  # percentages approved in PLAN.md
    0: [0, 0.1, 0.9, 7.7, 14.3, 16.6, 16.0, 11.8, 12.7, 19.9],
    1: [0.4, 1.0, 2.1, 4.4, 11.3, 19.0, 26.6, 20.0, 8.7, 6.4],
    2: [0, 0, 98, 0, 1, 0, 1, 0, 0, 0],
    3: [95, 0, 0, 0, 0.5, 0, 1.5, 0, 0, 3],
    4: [96, 0, 0, 0, 0, 0, 1, 3, 0, 0],
    5: [4.8, 12.7, 15.0, 13.7, 11.4, 9.0, 7.1, 5.5, 4.2, 16.5],
    6: [52, 5, 10, 6, 15, 6, 4, 2, 0, 0],
}


def test_targets_are_the_approved_percentages():
    positions, chances = all_typical_deals()
    targets = percentages(positions, chances)
    for row, approved in APPROVED.items():
        assert targets[row] == pytest.approx(approved, abs=0.051)
    # Owed first: 29% of deals with a later round, and never without one.
    owes = positions[:, 7] > 0
    has_later_round = positions[:, 6] > 0
    assert not owes[~has_later_round].any()
    assert chances[owes].sum() / chances[has_later_round].sum() == pytest.approx(0.29)


def test_typical_sets_are_within_3_points_of_the_targets(saved):
    assert largest_gap(saved["typical_validation"][0]) <= 3
    assert largest_gap(saved["typical_test"][0]) <= 3


def test_the_two_halves_of_typical_deals_never_share_a_twin():
    positions, chances = all_typical_deals()
    first = split_into_two_halves(positions, chances)
    keys = twin_keys(positions)
    assert not np.isin(keys[first], keys[~first]).any()
    assert chances[first].sum() == pytest.approx(0.5, abs=0.01)


# --- Stopping, resuming and the lock on test sets ---


def test_resuming_gives_the_same_result_as_one_full_run(saved, tmp_path):
    positions = saved["random_validation"][0][:200]
    full = score_all(positions, tmp_path, chunk=50, workers=2)

    # Pretend the run stopped: chunk 1 is missing and chunk 2 holds other deals.
    (tmp_path / "0001.npz").unlink()
    build_data.save_safely(tmp_path / "0002.npz", positions=positions[:50], payouts=full[:50])
    untouched = [(tmp_path / f"{n}.npz").stat().st_mtime_ns for n in ("0000", "0003")]

    assert np.array_equal(score_all(positions, tmp_path, chunk=50, workers=2), full)
    assert untouched == [(tmp_path / f"{n}.npz").stat().st_mtime_ns for n in ("0000", "0003")]


def test_test_sets_are_locked():
    for name in ("random_test", "typical_test"):
        with pytest.raises(PermissionError):
            load_set(name)
