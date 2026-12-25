// Runs the website's own code for test_site.py. Reads JSON, prints JSON.

import { readFileSync } from "node:fs";
import { compareChanges, loadModels, shareInWords } from "./docs/deals.js";
import { Simulator } from "./docs/simulator.js";

const { deals, chain, handWorked } = JSON.parse(readFileSync(0, "utf8"));
const data = JSON.parse(readFileSync(new URL("./docs/site_data.json", import.meta.url), "utf8"));
const { network, exact } = loadModels(data);
const list = ({ investor, founders, later }) => [investor, founders, later];

const scored = deals.map((deal) => {
  network.setDeal(deal);
  const { pick, best, right, givenUp, missPercent, changes } = compareChanges(deal, network, exact);
  return {
    network: list(network.estimate()),
    exact: list(exact(deal)),
    pick: pick?.term ?? null,
    best: best?.term ?? null,
    right,
    givenUp,
    missPercent,
    gains: changes.map((change) => change.exactGain ?? null),
  };
});

network.setDeal(chain.start);
const chained = chain.steps.map(([term, setting]) => {
  network.change(term, setting);
  const fresh = network.payoutsFrom(network.totalFromScratch(network.positions));
  return { fast: list(network.estimate()), fresh: list(fresh), changes: network.changes };
});

const byHand = handWorked.map(({ exit, terms }) => list(new Simulator(Float64Array.of(exit)).averagePayouts(terms)));

// A made-up deal whose miss is easy to work out by hand. The base deal pays the
// investor $1,000,000. The network prefers the lower price, but the higher
// preference pays $25,000 more.
const payouts = { now: 1_000_000, price: 1_040_000, preference: 1_065_000, other: 1_010_000 };
const madeUp = compareChanges(
  [4, 3, 2, 0, 0, 4, 0, 0],
  { estimate: () => ({ investor: 0 }), tryChange: (term) => ({ investor: term === 1 ? 2 : 1 }) },
  (deal) => ({
    investor: deal[1] === 2 ? payouts.price : deal[2] === 3 ? payouts.preference
      : deal[3] + deal[4] > 0 ? payouts.other : payouts.now,
  }),
);
const miss = { right: madeUp.right, dollars: madeUp.givenUp, percent: madeUp.missPercent };
const words = [0.001, 0.049, 0.05, 0.31, 2.5].map(shareInWords);

console.log(JSON.stringify({ scored, chained, byHand, miss, words }));
