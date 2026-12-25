// The exact simulator. The same steps as fast_simulator.py, one deal at a time.

/** The first place in a sorted list whose value is not below the target. */
function place(sorted, target) {
  let low = 0, high = sorted.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (sorted[middle] < target) low = middle + 1;
    else high = middle;
  }
  return low;
}

export class Simulator {
  /** exits: company sale prices in dollars, from lowest to highest. */
  constructor(exits) {
    this.exits = exits;
    this.sums = new Float64Array(exits.length + 1);
    exits.forEach((exit, i) => { this.sums[i + 1] = this.sums[i] + exit; });
  }

  /** Average payouts for one deal. A cap of null means no limit. */
  averagePayouts({ investment, pre_money, preference, extra_participation_cap: cap, dividend, years, dilution, owed_first }) {
    const { exits, sums } = this;
    const n = exits.length;
    const beforeDilution = investment / (investment + pre_money);
    const share = beforeDilution * (1 - dilution);
    const claim = investment * (preference + dividend * years);

    // Where each straight line starts: preference, sharing, cap reached, converting.
    const two = place(exits, owed_first);
    const three = place(exits, owed_first + claim);
    let four = n, five = n, flat = 0;
    if (cap !== null) {
      flat = claim + cap * investment;
      four = place(exits, owed_first + claim + (cap * investment) / share);
      five = place(exits, owed_first + flat / share);
    }
    const moneyLeft = (start, end) => sums[end] - sums[start] - owed_first * (end - start);

    const investor = (
      moneyLeft(two, three)
      + (1 - share) * claim * (four - three)
      + share * moneyLeft(three, four)
      + flat * (five - four)
      + share * moneyLeft(five, n)
    ) / n;
    const founderShare = (1 - beforeDilution) * (1 - dilution);
    const founders = ((moneyLeft(two, n) / n - investor) * founderShare) / (founderShare + dilution);
    return { investor, founders, later: sums[n] / n - investor - founders };
  }
}
