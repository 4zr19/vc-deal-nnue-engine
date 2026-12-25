// The NNUE-style network with fast updates. The same steps as fast_network.py.

const MILLION = 1_000_000;
export const WIDTH = 256;
const CHANGES_BEFORE_RECALCULATING = 1000;

/** One layer: multiply by the weights, add the starting values. */
function layer(weights, start, input) {
  return Array.from(start, (first, i) => {
    let sum = first;
    for (let j = 0; j < input.length; j++) sum += weights[i * input.length + j] * input[j];
    return sum;
  });
}

const between0And1 = (values) => values.map((value) => Math.min(Math.max(value, 0), 1));

export class Network {
  constructor(weights, averageExit) {
    this.weights = weights;
    this.averageExit = averageExit;
  }

  /** The 256 numbers for one setting of one term. */
  row(term, setting) {
    const start = (term * 10 + setting) * WIDTH;
    return this.weights["first_weights.weight"].subarray(start, start + WIDTH);
  }

  /** Add up the starting row and all 8 rows that are on. */
  totalFromScratch(positions) {
    const total = Float32Array.from(this.weights.first_start);
    positions.forEach((setting, term) => {
      const row = this.row(term, setting);
      for (let i = 0; i < WIDTH; i++) total[i] += row[i];
    });
    return total;
  }

  setDeal(positions) {
    this.positions = [...positions];
    this.total = this.totalFromScratch(positions);
    this.changes = 0;
  }

  /** The main NNUE idea: take one row out and put one row in. */
  totalAfter(term, setting) {
    const oldRow = this.row(term, this.positions[term]);
    const newRow = this.row(term, setting);
    return this.total.map((value, i) => value - oldRow[i] + newRow[i]);
  }

  change(term, setting) {
    if (setting === this.positions[term]) return;
    this.total = this.totalAfter(term, setting);
    this.positions[term] = setting;
    this.changes += 1;
    // Stops tiny rounding errors from building up.
    if (this.changes >= CHANGES_BEFORE_RECALCULATING) this.setDeal(this.positions);
  }

  estimate() {
    return this.payoutsFrom(this.total);
  }

  tryChange(term, setting) {
    return this.payoutsFrom(this.totalAfter(term, setting));
  }

  /** Run the small later layers. These are always calculated in full. */
  payoutsFrom(total) {
    const w = this.weights;
    let x = between0And1(Array.from(total));
    x = between0And1(layer(w["middle.0.weight"], w["middle.0.bias"], x));
    x = between0And1(layer(w["middle.1.weight"], w["middle.1.bias"], x));
    const [investor, founders] = layer(w["last.weight"], w["last.bias"], x)
      .map((value, i) => (value * w.spread[i] + w.average[i]) * MILLION);
    return { investor, founders, later: this.averageExit - investor - founders };
  }
}
