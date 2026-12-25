// Deals as 8 positions from 0 to 9, and the best single change for the investor.

import { Network } from "./network.js";
import { Simulator } from "./simulator.js";

export const BASE_DEAL = [4, 3, 2, 0, 0, 4, 0, 0];

// The changes the investor may ask for: [term number, step]. The same as evaluate.py.
const CHANGES = [[1, -1], [2, 1], [3, 1], [4, 1]];
const ONE_CENT = 0.01;

function unpack(text, NumberArray) {
  return new NumberArray(Uint8Array.from(atob(text), (letter) => letter.charCodeAt(0)).buffer);
}

/** Turn site_data.json into a simulator and a network. */
export function loadModels(data) {
  const terms = Object.keys(data.settings);
  const simulator = new Simulator(unpack(data.exits, Float64Array));
  const weights = Object.fromEntries(
    Object.entries(data.weights).map(([name, text]) => [name, unpack(text, Float32Array)]),
  );
  return {
    terms,
    simulator,
    network: new Network(weights, data.average_exit),
    exact: (positions) => simulator.averagePayouts(
      Object.fromEntries(terms.map((term, i) => [term, data.settings[term][positions[i]]])),
    ),
  };
}

/** A share of the payout in words, so a tiny miss never reads as 0.0%. */
export const shareInWords = (percent) => (percent < 0.05 ? "less than 0.1%" : `${percent.toFixed(1)}%`);

/**
 * Compare the possible changes. The network must already hold this deal.
 * Each gain is how much the investor's average payout rises, in dollars.
 * missPercent compares a miss with the investor's exact payout before any change.
 */
export function compareChanges(positions, network, exact) {
  const networkNow = network.estimate().investor;
  const exactNow = exact(positions).investor;
  const changes = CHANGES.map(([term, step]) => {
    const setting = positions[term] + step;
    if (setting < 0 || setting > 9) return { term, setting: null };
    const after = positions.with(term, setting);
    return {
      term,
      setting,
      networkGain: network.tryChange(term, setting).investor - networkNow,
      exactGain: exact(after).investor - exactNow,
    };
  });
  const possible = changes.filter((change) => change.setting !== null);
  if (possible.length === 0) return { changes, pick: null, best: null, givenUp: null, missPercent: null, right: null };
  const top = (key) => possible.reduce((a, b) => (b[key] > a[key] ? b : a));
  const pick = top("networkGain"), best = top("exactGain");
  const givenUp = best.exactGain - pick.exactGain;
  return { changes, pick, best, givenUp, missPercent: (100 * givenUp) / exactNow, right: givenUp <= ONE_CENT };
}
