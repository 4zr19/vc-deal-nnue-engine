// Runs the website's own code for test_site.py. Reads JSON, prints JSON.

import { readFileSync } from "node:fs";
import { compareChanges, loadModels } from "./docs/deals.js";
import { Simulator } from "./docs/simulator.js";

const { deals, chain, handWorked } = JSON.parse(readFileSync(0, "utf8"));
const data = JSON.parse(readFileSync(new URL("./docs/site_data.json", import.meta.url), "utf8"));
const { network, exact } = loadModels(data);
const list = ({ investor, founders, later }) => [investor, founders, later];

const scored = deals.map((deal) => {
  network.setDeal(deal);
  const { pick, best, right, givenUp, changes } = compareChanges(deal, network, exact);
  return {
    network: list(network.estimate()),
    exact: list(exact(deal)),
    pick: pick?.term ?? null,
    best: best?.term ?? null,
    right,
    givenUp,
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

console.log(JSON.stringify({ scored, chained, byHand }));
