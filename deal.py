"""The 8 deal inputs and the 10 settings each one can have.

All money amounts are in dollars. The ranges are our own choice, not market data.
"""

import math
from dataclasses import dataclass

MILLION = 1_000_000
NO_LIMIT = math.inf

# The settings of each input, from lowest to highest.
SETTINGS = {
    "investment": tuple(x * MILLION for x in (0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5)),
    "pre_money": tuple(x * MILLION for x in (5, 6, 7, 8, 10, 12, 15, 20, 25, 30)),
    # A multiple of the investment.
    "preference": (0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4),
    # Also a multiple of the investment. It limits only the money taken ON TOP of
    # the preference. 0 means no participation.
    "extra_participation_cap": (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, NO_LIMIT),
    "dividend": (0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12),
    "years": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
    "dilution": (0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70),
    "owed_first": tuple(x * MILLION for x in (0, 0.5, 1, 2, 3, 5, 10, 20, 30, 50)),
}


@dataclass(frozen=True)
class Deal:
    """The terms of one deal. The defaults are a simple base deal."""

    investment: float = 2 * MILLION
    pre_money: float = 8 * MILLION
    preference: float = 1
    extra_participation_cap: float = 0
    dividend: float = 0
    years: float = 5
    dilution: float = 0
    owed_first: float = 0

    @property
    def investor_share(self):
        """The investor's ownership at exit, after later dilution."""
        return self.investment / (self.investment + self.pre_money) * (1 - self.dilution)

    @property
    def founder_share(self):
        """The founders' ownership at exit, after later dilution."""
        return self.pre_money / (self.investment + self.pre_money) * (1 - self.dilution)

    @property
    def later_share(self):
        """Later investors own the diluted part."""
        return self.dilution

    @property
    def preference_claim(self):
        """Dollars the investor is owed if they keep the preference (A1)."""
        return self.investment * (self.preference + self.dividend * self.years)


def deal_from_positions(positions):
    """Build a deal from 8 numbers from 0 to 9, one per input in SETTINGS order."""
    if len(positions) != len(SETTINGS):
        raise ValueError("A deal needs exactly 8 positions.")
    if any(not 0 <= position <= 9 for position in positions):
        raise ValueError("Each position must be from 0 to 9.")
    return Deal(*(values[p] for values, p in zip(SETTINGS.values(), positions)))
