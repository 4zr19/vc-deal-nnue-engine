"""Payout calculator: when a company is sold, who gets what?

This version splits ONE exit and is written to be easy to read. simulator.py has
a faster version for many exits. The tests check that the two agree.

The labels A1 to A8 refer to the assumptions in README.md.
"""

from typing import NamedTuple


class Payouts(NamedTuple):
    investor: float
    founders: float
    later_investors: float


def split_exit(deal, exit_value):
    """Split one exit between the investor, the founders and later investors."""
    if exit_value < 0:
        raise ValueError("The exit value cannot be negative.")

    # Step 1: later investors are paid what they are owed first (A3).
    paid_first = min(exit_value, deal.owed_first)
    remaining = exit_value - paid_first

    # Step 2: the investor picks whichever pays more.
    # Option 1: keep the preference, then share in what is left, up to the cap (A2).
    preference_paid = min(remaining, deal.preference_claim)
    extra = min(
        deal.investor_share * (remaining - preference_paid),
        deal.extra_participation_cap * deal.investment,
    )
    keep_preference = preference_paid + extra
    # Option 2: convert, giving up the preference and dividends (A1).
    convert = deal.investor_share * remaining
    investor = max(keep_preference, convert)

    # Step 3: everyone else splits the rest in proportion to their shares.
    rest = remaining - investor
    other_shares = deal.founder_share + deal.later_share
    founders = rest * deal.founder_share / other_shares
    later_investors = paid_first + rest * deal.later_share / other_shares

    return Payouts(investor, founders, later_investors)
