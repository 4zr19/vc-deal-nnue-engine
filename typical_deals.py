"""Typical 2024-25 seed deals, based on published data and labeled assumptions.

PLAN.md lists the sources and says which percentages are our own assumptions.
"""

import math

import numpy as np

from deal import MILLION, NO_LIMIT, SETTINGS
from twins import twin_keys

DEALS_PER_SET = 2_000
LARGEST_ALLOWED_GAP = 3.0  # percentage points
NAMES = list(SETTINGS)


def bell_curve_shares(settings, middle, spread):
    """Share of deals nearest each setting, for a bell curve on a log scale."""
    edges = [math.sqrt(a * b) for a, b in zip(settings, settings[1:])]
    below = [0.5 * (1 + math.erf(math.log(x / middle) / spread / math.sqrt(2))) for x in edges]
    return np.diff([0, *below, 1])


def exact_shares(name, shares):
    """Turn {setting: share} into a list of 10 shares."""
    assert math.isclose(sum(shares.values()), 1)
    assert set(shares) <= set(SETTINGS[name])
    return np.array([shares.get(setting, 0) for setting in SETTINGS[name]])


def years_shares(middle=4.8, spread=0.7):
    """Share of exits in each year. The last setting means 10 years or more."""
    below = [
        0.5 * (1 + math.erf(math.log((year + 0.5) / middle) / spread / math.sqrt(2)))
        for year in SETTINGS["years"][:-1]
    ]
    return np.diff([0, *below, 1])


# Before the ownership rule. The rule changes the first two a little.
SHARES = {
    "investment": bell_curve_shares(SETTINGS["investment"], 3 * MILLION, 0.5),
    "pre_money": bell_curve_shares(SETTINGS["pre_money"], 15 * MILLION, 0.45),
    "preference": exact_shares("preference", {1: 0.98, 1.5: 0.01, 2: 0.01}),
    "extra_participation_cap": exact_shares(
        "extra_participation_cap", {0: 0.95, 1: 0.005, 2: 0.015, NO_LIMIT: 0.03}
    ),
    "dividend": exact_shares("dividend", {0: 0.96, 0.06: 0.01, 0.08: 0.03}),
    "years": years_shares(),
    "dilution": exact_shares(
        "dilution",
        {0: 0.52, 0.05: 0.05, 0.10: 0.10, 0.15: 0.06, 0.20: 0.15, 0.30: 0.06, 0.40: 0.04, 0.50: 0.02},
    ),
}
LOWEST_OWNERSHIP, HIGHEST_OWNERSHIP = 0.08, 0.30

# If there was a later round, 29% of deals owe later investors this much first.
SHARE_OWED_FIRST = 0.29
OWED_BY_DILUTION = {
    0.05: 1 * MILLION,
    0.10: 2 * MILLION,
    0.15: 3 * MILLION,
    0.20: 10 * MILLION,
    0.30: 30 * MILLION,
    0.40: 50 * MILLION,
    0.50: 50 * MILLION,
}


def all_typical_deals():
    """List every typical deal with its chance of being picked."""
    # Later dilution and money owed first go together.
    later = []
    for dilution, share in zip(SETTINGS["dilution"], SHARES["dilution"]):
        position = SETTINGS["dilution"].index(dilution)
        if share == 0:
            continue
        if dilution == 0:
            later.append((position, 0, share))
        else:
            owed = SETTINGS["owed_first"].index(OWED_BY_DILUTION[dilution])
            later.append((position, 0, share * (1 - SHARE_OWED_FIRST)))
            later.append((position, owed, share * SHARE_OWED_FIRST))

    # Every combination of the first six inputs with every later outcome.
    used = [np.flatnonzero(SHARES[name]) for name in NAMES[:6]]
    grid = np.stack(np.meshgrid(*used, range(len(later)), indexing="ij"), axis=-1).reshape(-1, 7)
    later = np.array(later)
    positions = np.column_stack([grid[:, :6], later[grid[:, 6], :2].astype(int)])
    chances = later[grid[:, 6], 2].copy()
    for column, name in enumerate(NAMES[:6]):
        chances *= SHARES[name][positions[:, column]]

    # The ownership rule.
    investment = np.array(SETTINGS["investment"])[positions[:, 0]]
    pre_money = np.array(SETTINGS["pre_money"])[positions[:, 1]]
    ownership = investment / (investment + pre_money)
    kept = (ownership >= LOWEST_OWNERSHIP) & (ownership <= HIGHEST_OWNERSHIP)
    return positions[kept], chances[kept] / chances[kept].sum()


def percentages(positions, weights=None):
    """Percentage of deals at each setting: 8 rows (inputs) by 10 columns (settings)."""
    table = np.array([np.bincount(column, weights, minlength=10) for column in np.transpose(positions)])
    return 100 * table / table.sum(axis=1, keepdims=True)


def split_into_two_halves(positions, chances):
    """Give every group of twins to one half, so the halves can never share a deal.

    Start with the most common group. Give each group to the half that keeps the
    two halves' percentages closest. This never looks at payouts.
    """
    _, group = np.unique(twin_keys(positions), return_inverse=True)
    group_chance = np.bincount(group, chances)

    # How much each group adds to each of the 80 settings.
    group_settings = np.zeros((len(group_chance), 80))
    for column in range(8):
        np.add.at(group_settings, (group, column * 10 + positions[:, column]), chances)

    difference = np.zeros(80)  # first half minus second half
    in_first_half = np.zeros(len(group_chance), dtype=bool)
    for g in np.argsort(-group_chance, kind="stable"):
        in_first_half[g] = difference @ group_settings[g] <= 0
        difference += group_settings[g] if in_first_half[g] else -group_settings[g]
    return in_first_half[group]


def typical_sets(seed):
    """Return 2,000 validation deals and 2,000 test deals. Repeats are allowed."""
    positions, chances = all_typical_deals()
    first_half = split_into_two_halves(positions, chances)
    rng = np.random.default_rng(seed)
    sets = []
    for half in (first_half, ~first_half):
        picked = rng.choice(
            np.flatnonzero(half), DEALS_PER_SET, p=chances[half] / chances[half].sum()
        )
        sets.append(positions[picked])
    return sets


def largest_gap(positions):
    """Largest difference from the targets, in percentage points."""
    return np.abs(percentages(positions) - percentages(*all_typical_deals())).max()


def describe_repeats(positions):
    """Return (truly different deals, % of the set made up by the 10 most common)."""
    _, counts = np.unique(twin_keys(positions), return_counts=True)
    return len(counts), 100 * np.sort(counts)[-10:].sum() / counts.sum()


def label(name, setting):
    if name in ("investment", "pre_money", "owed_first"):
        return f"${setting / MILLION:g}M"
    if name in ("dividend", "dilution"):
        return f"{100 * setting:g}%"
    if name == "years":
        return f"{setting}"
    return "no limit" if setting == NO_LIMIT else f"{setting:g}x"


def print_comparison(validation, test):
    """Show the target and actual percentage of every setting that is used."""
    target = percentages(*all_typical_deals())
    actual = [percentages(validation), percentages(test)]
    print(f"{'Input':<25}{'Setting':>9}{'Target':>9}{'Valid.':>9}{'Test':>9}{'Worst gap':>11}")
    for row, name in enumerate(NAMES):
        for column, setting in enumerate(SETTINGS[name]):
            values = [target[row, column], actual[0][row, column], actual[1][row, column]]
            if max(values) == 0:
                continue
            gap = max(abs(v - values[0]) for v in values[1:])
            flag = "  TOO BIG" if gap > LARGEST_ALLOWED_GAP else ""
            numbers = "".join(f"{v:>9.1f}" for v in values)
            print(f"{name:<25}{label(name, setting):>9}{numbers}{gap:>11.1f}{flag}")
    print()
    for title, positions in (("Typical validation", validation), ("Typical test", test)):
        different, top_ten = describe_repeats(positions)
        print(
            f"{title}: {len(positions):,} deals, {different} truly different; "
            f"the 10 most common make up {top_ten:.1f}%; largest gap {largest_gap(positions):.1f} points"
        )
