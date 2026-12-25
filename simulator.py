"""Exact simulator: the average payouts of a deal over the 10,000 fixed exits.

Run it with:  python simulator.py
"""

import numpy as np

from deal import MILLION, NO_LIMIT, Deal
from exits import fixed_exits
from payout import Payouts


def split_many_exits(deal, exits):
    """Same rules as payout.split_exit, but for a whole array of exits at once."""
    paid_first = np.minimum(exits, deal.owed_first)
    remaining = exits - paid_first

    preference_paid = np.minimum(remaining, deal.preference_claim)
    extra = np.minimum(
        deal.investor_share * (remaining - preference_paid),
        deal.extra_participation_cap * deal.investment,
    )
    investor = np.maximum(preference_paid + extra, deal.investor_share * remaining)

    rest = remaining - investor
    other_shares = deal.founder_share + deal.later_share
    founders = rest * deal.founder_share / other_shares
    later_investors = paid_first + rest * deal.later_share / other_shares
    return Payouts(investor, founders, later_investors)


def average_payouts(deal, exits):
    """Return the average payout of each group, in dollars."""
    return Payouts(*(float(np.mean(amounts)) for amounts in split_many_exits(deal, exits)))


if __name__ == "__main__":
    exits = fixed_exits()
    # Change or add deals here to try different terms.
    examples = {
        "Base deal": Deal(),
        "Preference 2x": Deal(preference=2),
        "Extra participation cap 1x": Deal(extra_participation_cap=1),
        "Extra participation, no limit": Deal(extra_participation_cap=NO_LIMIT),
        "Pre-money $7M": Deal(pre_money=7 * MILLION),
        "50% dilution, $3M owed first": Deal(dilution=0.5, owed_first=3 * MILLION),
    }
    print("Base deal: $2M invested at $8M pre-money, 1x preference, nothing else.")
    print("Every other row changes only what it names.")
    print(f"Averages over {len(exits):,} fixed exits, in $M:\n")
    print(f"{'Deal':<31}{'Investor':>10}{'Founders':>10}{'Later':>10}{'Total':>10}")
    for name, deal in examples.items():
        payouts = average_payouts(deal, exits)
        row = "".join(f"{x / MILLION:>10.3f}" for x in (*payouts, sum(payouts)))
        print(f"{name:<31}{row}")
    print(f"\nAverage exit: {np.mean(exits) / MILLION:.3f}")
