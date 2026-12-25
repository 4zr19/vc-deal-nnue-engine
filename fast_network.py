"""The NNUE-style network with fast first-layer updates.

The first layer adds up one row of 256 numbers for each of the 8 settings that
are on. When one term changes, only two rows matter: subtract the old one and add
the new one. The other 7 stay in the running total.

Run a small demo with:  python fast_network.py
"""

from pathlib import Path

import numpy as np

from deal import SETTINGS
from models import AVERAGE_EXIT, MILLION, load_model
from payout import Payouts

BEST_NETWORK = Path(__file__).parent / "models" / "nnue_run1.pt"
CHANGES_BEFORE_RECALCULATING = 1_000
TERMS = {name: number for number, name in enumerate(SETTINGS)}


def update_total(total, old_row, new_row):
    """The main NNUE idea: swap one row instead of adding up all of them again."""
    return total - old_row + new_row


class FastNetwork:
    """Keeps one current deal and its first-layer running total.

    Settings are positions from 0 to 9, as in deal.py.
    """

    def __init__(self, path=BEST_NETWORK):
        weights = {name: value.numpy() for name, value in load_model(path).state_dict().items()}
        self.rows = weights["first_weights.weight"].reshape(8, 10, -1)  # term, setting, 256 numbers
        self.start = weights["first_start"]
        self.later = [
            (weights[f"middle.{i}.weight"], weights[f"middle.{i}.bias"]) for i in range(2)
        ]
        self.last = weights["last.weight"], weights["last.bias"]
        self.spread, self.average = weights["spread"], weights["average"]
        self.recalculations = 0

    def set_deal(self, positions):
        """Start from a new deal. This calculates the running total from scratch."""
        positions = [int(p) for p in positions]
        if len(positions) != 8 or not all(0 <= p <= 9 for p in positions):
            raise ValueError("A deal needs 8 positions from 0 to 9.")
        self.positions = positions
        self.recalculate()

    def recalculate(self):
        """Add up the starting row and all 8 rows that are on."""
        self.total = self.start + self.rows[range(8), self.positions].sum(axis=0)
        self.changes = 0
        self.recalculations += 1

    def total_after(self, term, setting):
        """The running total if one term changed. The current deal stays the same."""
        if not 0 <= setting <= 9:
            raise ValueError("A setting must be from 0 to 9.")
        number = TERMS[term]
        old = self.positions[number]
        if setting == old:
            return self.total
        return update_total(self.total, self.rows[number, old], self.rows[number, setting])

    def change(self, term, setting):
        """Change one term of the current deal, using the fast update."""
        self.total = self.total_after(term, setting)
        self.positions[TERMS[term]] = setting
        self.changes += 1
        if self.changes >= CHANGES_BEFORE_RECALCULATING:
            self.recalculate()  # stops tiny rounding errors from building up

    def try_change(self, term, setting):
        """Estimate the payouts after one change, without keeping it."""
        return self.payouts_from(self.total_after(term, setting))

    def estimate(self):
        """Estimate the payouts of the current deal."""
        return self.payouts_from(self.total)

    def payouts_from(self, total):
        """Run the small later layers. These are always calculated in full."""
        x = np.minimum(np.maximum(total, 0), 1)
        for weights, start in self.later:
            x = np.minimum(np.maximum(weights @ x + start, 0), 1)
        two = (self.last[0] @ x + self.last[1]) * self.spread + self.average
        investor, founders = (float(value) * MILLION for value in two)
        return Payouts(investor, founders, AVERAGE_EXIT - investor - founders)


def main():
    from deal import deal_from_positions
    from exits import fixed_exits
    from simulator import average_payouts

    def show(name, payouts):
        print(f"  {name:<28}" + "".join(f"{amount:>16,.2f}" for amount in payouts))

    network = FastNetwork()
    # $2M at $8M pre-money, 1x preference, no participation, 0% dividend, 5 years
    deal = [4, 3, 2, 0, 0, 4, 0, 0]
    network.set_deal(deal)
    print(f"{'Average payouts in dollars':<30}{'Investor':>16}{'Founders':>16}{'Later':>16}")
    print("\nBase deal")
    show("Network", network.estimate())
    show("Exact simulator", average_payouts(deal_from_positions(deal), fixed_exits()))

    network.change("dividend", 5)
    deal[TERMS["dividend"]] = 5
    fresh = FastNetwork()
    fresh.set_deal(deal)
    print("\nAfter changing the dividend from 0% to 5%")
    show("Network, fast update", network.estimate())
    show("Network, full recalculation", fresh.estimate())
    show("Exact simulator", average_payouts(deal_from_positions(deal), fixed_exits()))


if __name__ == "__main__":
    main()
