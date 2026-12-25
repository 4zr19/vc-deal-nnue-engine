"""Find hidden twins: different deals that always pay exactly the same.

A payout depends only on five things: ownership before dilution, dollars owed
under the preference (including dividends), the extra participation cap in
dollars, later dilution, and money owed to later investors first. Deals that
match on all five are twins.
"""

import numpy as np

from deal import MILLION, NO_LIMIT, SETTINGS

# Whole numbers instead of decimals, so that equal amounts compare as equal.
QUARTER_MILLION = MILLION / 4
INVESTMENT = np.array([round(x / QUARTER_MILLION) for x in SETTINGS["investment"]])
PRE_MONEY = np.array([round(x / QUARTER_MILLION) for x in SETTINGS["pre_money"]])
PREFERENCE = np.array([round(x * 100) for x in SETTINGS["preference"]])
DIVIDEND = np.array([round(x * 100) for x in SETTINGS["dividend"]])
YEARS = np.array(SETTINGS["years"])
CAP = np.array([-1 if x == NO_LIMIT else round(x * 4) for x in SETTINGS["extra_participation_cap"]])


def twin_keys(positions):
    """Return one number per deal. Two deals are twins if their numbers match.

    positions has one row per deal and 8 columns, in SETTINGS order.
    """
    positions = np.asarray(positions, dtype=np.int64)
    investment = INVESTMENT[positions[:, 0]]
    pre_money = PRE_MONEY[positions[:, 1]]
    cap = CAP[positions[:, 3]]

    # Ownership as a fraction in lowest terms: $1M at $5M is the same as $2M at $10M.
    divisor = np.gcd(investment, pre_money)
    owed = investment * (
        PREFERENCE[positions[:, 2]] + DIVIDEND[positions[:, 4]] * YEARS[positions[:, 5]]
    )
    cap_dollars = np.where(cap == -1, 999, investment * cap)  # the largest real one is 400

    # Pack the parts into one number. Each part is smaller than its multiplier.
    key = investment // divisor
    for part, multiplier in (
        (pre_money // divisor, 1_000),
        (owed, 100_000),
        (cap_dollars, 1_000),
        (positions[:, 6], 10),  # later dilution
        (positions[:, 7], 10),  # owed first
    ):
        key = key * multiplier + part
    return key
