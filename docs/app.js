// The page: the punch card, the answers and the running total.

import { BASE_DEAL, compareChanges, loadModels, shareInWords } from "./deals.js";
import { WIDTH } from "./network.js";
import { showResults } from "./results.js";

const LATER_LAYER_WORK = 9280;

const trim = (value) => String(Number(value.toFixed(2)));
const millions = (value) => (value === 0 ? "$0" : `$${trim(value / 1e6)}M`);
const times = (value) => `${trim(value)}x`;
const percent = (value) => `${trim(value * 100)}%`;
const inMillions = (value) => trim(value / 1e6);

// For each term: its name, its value in words, the number on the card, and what it means.
const TERMS = {
  investment: ["Investment", millions, inMillions, "The money the investor puts in."],
  pre_money: ["Pre-money value", millions, inMillions,
    "What the company is worth before the investment. A lower value gives the investor a larger share."],
  preference: ["Preference", times, trim,
    "What the investor gets back before the founders are paid, as a multiple of the investment."],
  extra_participation_cap: ["Extra participation cap",
    (value) => (value === null ? "no limit" : value === 0 ? "no extra" : times(value)),
    (value) => (value === null ? "∞" : trim(value)),
    "The most the investor can take on top of the preference while still sharing in the rest, as a multiple of the investment."],
  dividend: ["Dividend", percent, (value) => trim(value * 100),
    "A yearly percentage of the investment that is added to the preference."],
  years: ["Years to sale", (value) => (value === 1 ? "1 year" : `${value} years`), trim,
    "How long until the company is sold. This only matters if there is a dividend."],
  dilution: ["Later dilution", percent, (value) => trim(value * 100),
    "The share of the company that goes to later investors. It shrinks everyone else's share."],
  owed_first: ["Owed to later investors first", millions, inMillions,
    "Money that later investors get before anyone else is paid."],
};

const $ = (id) => document.getElementById(id);
const money = (value) => `${Math.round(value) < 0 ? "−" : ""}$${Math.abs(Math.round(value)).toLocaleString("en-US")}`;
const gain = (value) => (Math.round(value) > 0 ? "+" : "") + money(value);

let data, models, terms, positions;

const nameOf = (term) => TERMS[terms[term]][0];
const settingOf = (term, setting) => TERMS[terms[term]][1](data.settings[terms[term]][setting]);

function make(tag, text = "", className = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  return element;
}

// --- The punch card ---

function buildCard() {
  $("terms").replaceChildren(...terms.map((key, term) => {
    const row = make("div", "", "term");
    const label = make("p", "", "term-name");
    const name = make("span", TERMS[key][0]);
    name.id = `name-${term}`;
    row.role = "radiogroup";
    row.setAttribute("aria-labelledby", name.id);
    const now = make("strong");
    now.id = `now-${term}`;
    label.append(name, " ", now);
    const slots = make("div", "", "slots");
    data.settings[key].forEach((value, setting) => {
      const slot = make("label", "", "slot");
      const input = make("input");
      input.type = "radio";
      input.name = key;
      input.value = setting;
      input.ariaLabel = settingOf(term, setting);
      input.addEventListener("change", () => changeTerm(term, setting));
      input.addEventListener("focus", () => { $("meaning").textContent = `${TERMS[key][0]}: ${TERMS[key][3]}`; });
      slot.append(input, make("span", TERMS[key][2](value)));
      slots.append(slot);
    });
    row.append(label, slots);
    return row;
  }));
}

/** Punch the current settings, and outline the slot that was just left. */
function showCard(left) {
  document.querySelectorAll(".slot").forEach((slot, i) => {
    const term = Math.floor(i / 10), setting = i % 10;
    slot.firstChild.checked = positions[term] === setting;
    slot.classList.toggle("left", left?.term === term && left.setting === setting);
  });
  positions.forEach((setting, term) => { $(`now-${term}`).textContent = settingOf(term, setting); });
}

// --- The answers ---

function showPayouts() {
  const network = models.network.estimate(), exact = models.exact(positions);
  const groups = { investor: "Investor", founders: "Founders", later: "Later investors" };
  $("payouts").replaceChildren(...Object.entries(groups).map(([key, name]) => {
    const row = make("tr");
    const head = make("th", name);
    head.scope = "row";
    row.append(head, make("td", money(network[key])), make("td", money(exact[key])),
      make("td", money(Math.abs(network[key] - exact[key])), "off"));
    return row;
  }));
}

function showChanges() {
  const { changes, pick, best, givenUp, missPercent, right } = compareChanges(positions, models.network, models.exact);
  const words = ({ term, setting }) => `${nameOf(term).toLowerCase()} to ${settingOf(term, setting)}`;
  if (pick === null) {
    $("verdict").textContent = "None of these terms can move further in the investor's favor.";
  } else if (right) {
    $("verdict").textContent = `The network gets it right: ${words(pick)}.`;
  } else {
    $("verdict").textContent = `The network gets it wrong. It picks ${words(pick)}, but ${words(best)} is worth ${money(givenUp)} more. That miss is ${shareInWords(missPercent)} of the investor's payout.`;
  }
  $("verdict").classList.toggle("wrong", pick !== null && !right);

  $("changes").replaceChildren(...changes.map((change) => {
    const row = make("tr"), head = make("th");
    head.scope = "row";
    if (change.setting === null) {
      head.textContent = nameOf(change.term);
      const cell = make("td", "Already at its last setting");
      cell.colSpan = 2;
      row.append(head, cell);
      return row;
    }
    const button = make("button", `${nameOf(change.term)} to ${settingOf(change.term, change.setting)}`);
    button.type = "button";
    button.dataset.term = change.term;
    button.addEventListener("click", () => {
      changeTerm(change.term, change.setting);
      // The buttons were rebuilt, so put the keyboard back where it was.
      ($("changes").querySelector(`[data-term="${change.term}"]`) ?? $("changes").querySelector("button"))?.focus();
    });
    head.append(button);
    row.append(head, make("td", gain(change.networkGain), change === pick ? "top" : ""),
      make("td", gain(change.exactGain), change === best ? "top" : ""));
    return row;
  }));
}

// --- The running total ---

/** Draw 256 numbers as bars: above the middle line is positive, below is negative. */
function drawStrip(canvas, numbers, scale) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const sharp = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * sharp);
  canvas.height = Math.round(height * sharp);
  const pen = canvas.getContext("2d");
  pen.fillStyle = getComputedStyle(canvas).color;
  const step = canvas.width / WIDTH, middle = canvas.height / 2;
  pen.fillRect(0, middle - sharp / 2, canvas.width, sharp);
  numbers.forEach((value, i) => {
    const size = Math.min(Math.abs(value) / scale, 1) * middle;
    pen.fillRect(i * step, value > 0 ? middle - size : middle, step * 0.72, size);
  });
}

let strips = [];

function drawStrips() {
  const scale = Math.max(...strips.flatMap(({ numbers }) => Array.from(numbers, Math.abs)));
  strips.forEach(({ canvas, numbers }) => drawStrip(canvas, numbers, scale));
}

function showStrips(list) {
  strips = list.map(([label, numbers, kind]) => {
    const canvas = make("canvas");
    canvas.role = "img";
    canvas.ariaLabel = `${label}: 256 numbers drawn as bars`;
    return { label, numbers, kind, canvas };
  });
  $("strips").replaceChildren(...strips.map(({ label, kind, canvas }) => {
    const figure = make("figure", "", kind);
    figure.append(make("figcaption", label), canvas);
    return figure;
  }));
  drawStrips();
}

function showFromScratch() {
  $("swap-text").textContent = "It added up all 8 rows that are punched, plus a starting row. Each row holds 256 numbers. Change one term to see the shortcut.";
  showStrips([["Running total", models.network.total, "total"]]);
  $("swap-example").textContent = "";
  $("swap-work").textContent = `First layer: 2,304 calculations. Later layers: ${LATER_LAYER_WORK.toLocaleString("en-US")}.`;
}

function showSwap(term, from, to, before) {
  const { network } = models;
  const oldRow = network.row(term, from), newRow = network.row(term, to), after = network.total;
  const name = nameOf(term), was = settingOf(term, from), is = settingOf(term, to);
  $("swap-text").textContent = `${name} went from ${was} to ${is}. The network took one row out of its running total and put one row in. The other 7 rows stayed.`;
  showStrips([
    ["Running total before", before, "total"],
    [`Take out: ${name}, ${was}`, oldRow, "out"],
    [`Put in: ${name}, ${is}`, newRow, "in"],
    ["Running total now", after, "total"],
  ]);

  // One of the 256 numbers as a sum: the one that moved most.
  let most = 0;
  for (let i = 1; i < WIDTH; i++) {
    if (Math.abs(newRow[i] - oldRow[i]) > Math.abs(newRow[most] - oldRow[most])) most = i;
  }
  const number = (value) => value.toFixed(3).replace("-", "−");
  const inBrackets = (value) => (value < 0 ? `(${number(value)})` : number(value));
  $("swap-example").textContent = `Number ${most + 1} of 256 moved most: ${number(before[most])} − ${inBrackets(oldRow[most])} + ${inBrackets(newRow[most])} = ${number(after[most])}.`;

  const fresh = network.payoutsFrom(network.totalFromScratch(positions)).investor;
  const gap = Math.abs(fresh - network.estimate().investor);
  $("swap-work").textContent = `First layer: 512 calculations instead of 2,304. Later layers: ${LATER_LAYER_WORK.toLocaleString("en-US")} either way, so the whole estimate is only a little faster. Adding everything up from scratch gives the same investor payout, to within $${Math.max(gap, 0.01).toFixed(2)}.`;
}

// --- Changing the deal ---

function changeTerm(term, setting) {
  const from = positions[term];
  if (from === setting) return;
  const before = models.network.total;
  models.network.change(term, setting);
  positions = positions.with(term, setting);
  showCard({ term, setting: from });
  showPayouts();
  showChanges();
  showSwap(term, from, setting, before);
  $("meaning").textContent = `${nameOf(term)}: ${TERMS[terms[term]][3]}`;
}

function newDeal(deal) {
  positions = [...deal];
  models.network.setDeal(positions);
  showCard();
  showPayouts();
  showChanges();
  showFromScratch();
  $("meaning").textContent = "Each row has 10 settings, and one is always punched. These 80 slots are exactly what the network sees.";
}

async function start() {
  const response = await fetch("site_data.json");
  if (!response.ok) throw new Error(`site_data.json: ${response.status}`);
  data = await response.json();
  models = loadModels(data);
  terms = models.terms;
  $("play").hidden = $("swap").hidden = false;
  buildCard();
  showResults(data);
  newDeal(BASE_DEAL);
  $("base").addEventListener("click", () => newDeal(BASE_DEAL));
  $("random").addEventListener("click", () => newDeal(BASE_DEAL.map(() => Math.floor(Math.random() * 10))));
  new ResizeObserver(drawStrips).observe($("strips"));
}

start().catch((error) => {
  console.error(error);
  $("problem").textContent = "The network didn't load. Check your connection and reload the page.";
  $("problem").hidden = false;
});
