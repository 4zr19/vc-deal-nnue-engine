"""A well-optimized exact simulator. It gives the same answers as simulator.py.

As the exit grows, the investor's payout follows straight lines:

    1. later investors take everything                   -> investor gets 0
    2. the preference is being paid                      -> investor gets every dollar
    3. the preference is paid, and they share the rest   -> investor gets their share
    4. the extra participation cap is reached            -> investor's payout is flat
    5. converting pays more                              -> investor gets their share of all

So there is no need to visit 10,000 exits. Find where each part starts, and use
running sums of the sorted exits that were prepared in advance.
"""

from bisect import bisect_left

import numpy as np

from deal import NO_LIMIT, SETTINGS
from exits import fixed_exits
from payout import Payouts

VALUES = [list(values) for values in SETTINGS.values()]
VALUE_ARRAYS = [np.array(values, dtype=float) for values in VALUES]


class FastSimulator:
    def __init__(self, exits=None):
        self.exits = np.sort(fixed_exits() if exits is None else np.asarray(exits, dtype=float))
        self.sums = np.concatenate([[0.0], np.cumsum(self.exits)])
        self.count = len(self.exits)
        self.average_exit = self.sums[-1] / self.count
        # Plain lists are faster than arrays for one deal at a time.
        self.exit_list, self.sum_list = self.exits.tolist(), self.sums.tolist()

    def score(self, positions):
        """Average payouts of one deal, given as 8 positions from 0 to 9."""
        return self.average_payouts(*[values[p] for values, p in zip(VALUES, positions)])

    def average_payouts(self, investment, pre_money, preference, cap, dividend, years, dilution, owed_first):
        exits, sums, n = self.exit_list, self.sum_list, self.count
        before_dilution = investment / (investment + pre_money)
        share = before_dilution * (1 - dilution)
        claim = investment * (preference + dividend * years)

        # Where parts 2, 3, 4 and 5 start, as places in the sorted list of exits.
        two = bisect_left(exits, owed_first)
        three = bisect_left(exits, owed_first + claim)
        if cap == NO_LIMIT:
            four = five = n
            flat = 0.0
        else:
            flat = claim + cap * investment
            four = bisect_left(exits, owed_first + claim + cap * investment / share)
            five = bisect_left(exits, owed_first + flat / share)

        # Money left after paying later investors, added up over each part.
        part_two = sums[three] - sums[two] - owed_first * (three - two)
        part_three = sums[four] - sums[three] - owed_first * (four - three)
        part_five = sums[n] - sums[five] - owed_first * (n - five)
        remaining = (sums[n] - sums[two] - owed_first * (n - two)) / n

        investor = (
            part_two
            + (1 - share) * claim * (four - three)
            + share * part_three
            + flat * (five - four)
            + share * part_five
        ) / n
        founder_share = (1 - before_dilution) * (1 - dilution)
        founders = (remaining - investor) * founder_share / (founder_share + dilution)
        return Payouts(investor, founders, sums[n] / n - investor - founders)

    def score_many(self, positions):
        """The same for many deals at once. Returns one row of 3 payouts per deal."""
        positions = np.asarray(positions)
        investment, pre_money, preference, cap, dividend, years, dilution, owed_first = (
            values[positions[:, i]] for i, values in enumerate(VALUE_ARRAYS)
        )
        n = self.count
        before_dilution = investment / (investment + pre_money)
        share = before_dilution * (1 - dilution)
        claim = investment * (preference + dividend * years)
        no_limit = np.isinf(cap)
        cap_dollars = np.where(no_limit, 0, cap) * investment
        flat = claim + cap_dollars

        def place(value):
            return np.searchsorted(self.exits, value)

        two = place(owed_first)
        three = place(owed_first + claim)
        four = np.where(no_limit, n, place(owed_first + claim + cap_dollars / share))
        five = np.where(no_limit, n, place(owed_first + flat / share))

        def money_left(start, end):
            return self.sums[end] - self.sums[start] - owed_first * (end - start)

        investor = (
            money_left(two, three)
            + (1 - share) * claim * (four - three)
            + share * money_left(three, four)
            + flat * (five - four)
            + share * money_left(five, n)
        ) / n
        founder_share = (1 - before_dilution) * (1 - dilution)
        founders = (money_left(two, n) / n - investor) * founder_share / (founder_share + dilution)
        return np.column_stack([investor, founders, self.average_exit - investor - founders])
