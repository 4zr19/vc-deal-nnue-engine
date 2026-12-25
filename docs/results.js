// The saved test results, as sentences and tables.

import { shareInWords } from "./deals.js";

const RANDOM = "Random deals";
const TYPICAL = "Typical deals, counting repeats";
const TYPICAL_ONCE = "Typical deals, each different deal once";
const CHAIN = "One change after another, per deal";

const dollars = (value) => `$${Math.round(value).toLocaleString("en-US")}`;
const percent = (value) => `${value.toFixed(1)}%`;

/** The numbers used inside sentences on the page. */
export function facts(data) {
  const random = data.results[RANDOM], typical = data.results[TYPICAL];
  const speed = data.speed[CHAIN];
  return {
    randomDeals: random.deals.toLocaleString("en-US"),
    investorError: dollars(random.models.nnue_run1.average_error[0]),
    foundersError: dollars(random.models.nnue_run1.average_error[1]),
    right: percent(random.models.nnue_run1.right),
    ruleRight: percent(random.models.one_line_rule.right),
    wrongPicks: data.misses.wrong_picks.toLocaleString("en-US"),
    typicalMiss: dollars(data.misses.typical_dollars),
    typicalMissPercent: shareInWords(data.misses.typical_percent),
    averageMiss: dollars(data.misses.average_dollars),
    averageMissPercent: shareInWords(data.misses.average_percent),
    typicalRight: percent(typical.models.nnue_run1.right),
    typicalRuleRight: percent(typical.models.one_line_rule.right),
    timesFaster: (speed["Network, fast updates"] / speed["Simulator, optimized"]).toFixed(1),
    typicalHard: String(typical.hard_deals),
  };
}

const MODELS = {
  one_line_rule: "One-line rule",
  linear: "Linear model",
  small_run2: "Small network",
  nnue_run1: "NNUE-style network",
};

/**
 * On small screens the CSS turns each row into a block, using data-head as labels.
 * The roles keep it a table for screen readers there.
 */
function table(caption, heads, rows) {
  const element = document.createElement("table");
  element.role = "table";
  element.ariaLabel = caption;
  const top = element.createTHead().insertRow();
  top.role = "row";
  for (const head of heads) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.role = "columnheader";
    cell.textContent = head;
    top.append(cell);
  }
  const body = element.createTBody();
  for (const { cells: [name, ...values], strong } of rows) {
    const row = body.insertRow();
    row.role = "row";
    row.classList.toggle("strong", Boolean(strong));
    const cell = document.createElement("th");
    cell.scope = "row";
    cell.role = "rowheader";
    cell.textContent = name;
    row.append(cell);
    values.forEach((value, i) => {
      const box = row.insertCell();
      box.role = "cell";
      box.dataset.head = heads[i + 1];
      box.textContent = value;
    });
  }
  const sheet = document.createElement("div");
  sheet.className = "sheet";
  sheet.append(element);
  const block = document.createElement("div");
  const title = document.createElement("h3");
  title.textContent = caption;
  block.append(title, sheet);
  return block;
}

function accuracyTable(caption, summary) {
  const heads = [
    "Model", "Investor error", "Founders error", "Investor, worst 1%", "Founders, worst 1%",
    "Best change picked", "Lost to wrong picks",
  ];
  const rows = Object.entries(summary.models).map(([name, m]) => ({
    strong: name === "nnue_run1",
    cells: [
      MODELS[name],
      ...(m.average_error ? [...m.average_error, ...m.worst_one_percent].map(dollars) : Array(4).fill("–")),
      percent(m.right),
      dollars(m.given_up),
    ],
  }));
  return table(caption, heads, rows);
}

export function showResults(data) {
  const { results, speed } = data;
  const count = (value) => value.toLocaleString("en-US");
  document.getElementById("accuracy").replaceChildren(
    accuracyTable(`${count(results[RANDOM].deals)} random deals`, results[RANDOM]),
    accuracyTable(`${count(results[TYPICAL].deals)} typical 2024-25 seed deals, counting repeats`, results[TYPICAL]),
    accuracyTable(
      `The ${count(results[TYPICAL_ONCE].truly_different)} truly different typical deals, each counted once`,
      results[TYPICAL_ONCE],
    ),
  );
  document.getElementById("speed").replaceChildren(table(
    "Time to score a deal after one change, on one CPU core in Python",
    ["Method", "Millionths of a second"],
    Object.entries(speed[CHAIN]).map(([name, time]) => ({ cells: [name, time.toFixed(2)] })),
  ));
  for (const [name, text] of Object.entries(facts(data))) {
    for (const element of document.querySelectorAll(`[data-fact="${name}"]`)) element.textContent = text;
  }
}
