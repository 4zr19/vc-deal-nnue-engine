"""The website's calculations must match the Python ones. Needs Node.js."""

import json
import math
import re
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from build_site import SITE_DATA, site_data
from deal import MILLION, Deal
from evaluate import CHANGES, investor_after_changes, judge_picks
from fast_network import FastNetwork
from fast_simulator import FastSimulator
from misses import MISSES, measure_misses, miss_sizes
from test_payout import HAND_WORKED

FOLDER = Path(__file__).parent
DOCS = FOLDER / "docs"
SIMULATOR = FastSimulator()
NETWORK = FastNetwork()
EXAMPLES = [example.values for example in HAND_WORKED]

_random = np.random.default_rng(6)
DEALS = _random.integers(0, 10, (1_000, 8))
DEALS[0] = [4, 3, 2, 0, 0, 4, 0, 0]  # the base deal
DEALS[1, 1:5] = [0, 9, 9, 9]  # no possible change
STEPS = [[int(_random.integers(8)), int(_random.integers(10))] for _ in range(1_500)]


@pytest.fixture(scope="module")
def site():
    """What the website's own code calculates."""
    hand_worked = []
    for exit_value, terms, *_ in EXAMPLES:
        deal = asdict(Deal(investment=2 * MILLION, pre_money=8 * MILLION, preference=1, **terms))
        if math.isinf(deal["extra_participation_cap"]):
            deal["extra_participation_cap"] = None
        hand_worked.append({"exit": exit_value * MILLION, "terms": deal})
    question = {
        "deals": DEALS.tolist(),
        "chain": {"start": DEALS[0].tolist(), "steps": STEPS},
        "handWorked": hand_worked,
    }
    run = subprocess.run(
        ["node", "site_test_runner.mjs"],
        input=json.dumps(question), capture_output=True, text=True, cwd=FOLDER, timeout=60,
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def column(site, name):
    return np.array([row[name] for row in site["scored"]], dtype=float)


def test_simulator_on_the_hand_worked_examples(site):
    expected = np.array([row[2:] for row in EXAMPLES], dtype=float) * MILLION
    np.testing.assert_allclose(site["byHand"], expected, rtol=0, atol=0.01)


def test_simulator_matches_python_within_one_cent(site):
    np.testing.assert_allclose(column(site, "exact"), SIMULATOR.score_many(DEALS), rtol=0, atol=0.01)


def python_network(deals):
    estimates = []
    for deal in deals:
        NETWORK.set_deal(deal)
        estimates.append(NETWORK.estimate())
    return np.array(estimates)


def test_network_matches_python_within_10_dollars(site):
    np.testing.assert_allclose(column(site, "network"), python_network(DEALS), rtol=0, atol=10)


def test_fast_updates_match_a_full_recalculation(site):
    fast, fresh = (np.array([step[key] for step in site["chained"]]) for key in ("fast", "fresh"))
    np.testing.assert_allclose(fast, fresh, rtol=0, atol=10)
    assert max(step["changes"] for step in site["chained"]) == 999  # then it starts again from 0


def test_best_changes_match_python(site):
    truth = investor_after_changes(SIMULATOR.score_many, DEALS)
    estimates = investor_after_changes(python_network, DEALS)
    can_move = np.isfinite(truth).any(axis=1)
    terms = np.array([term for _, term, _ in CHANGES])
    assert not can_move[1]
    assert site["scored"][1]["pick"] is None and site["scored"][1]["best"] is None

    picks = estimates[can_move].argmax(axis=1)
    assert column(site, "pick")[can_move].tolist() == terms[picks].tolist()
    assert column(site, "best")[can_move].tolist() == terms[truth[can_move].argmax(axis=1)].tolist()
    right, given_up = judge_picks(picks, truth[can_move])
    assert column(site, "right")[can_move].astype(bool).tolist() == right.tolist()
    np.testing.assert_allclose(column(site, "givenUp")[can_move], given_up, rtol=0, atol=0.01)

    now = SIMULATOR.score_many(DEALS)[:, :1]
    percent = 100 * given_up / now[can_move, 0]
    assert (percent > 0).any()  # some picks really are wrong
    np.testing.assert_allclose(column(site, "missPercent")[can_move], percent, rtol=0, atol=1e-6)

    gains = np.where(np.isfinite(truth), truth - now, np.nan)
    np.testing.assert_allclose(column(site, "gains"), gains, rtol=0, atol=0.01)


def test_a_miss_worked_out_by_hand(site):
    # $1,065,000 - $1,040,000 = $25,000, which is 2.5% of $1,000,000.
    assert site["miss"] == {"right": False, "dollars": 25_000, "percent": 2.5}
    assert site["words"] == ["less than 0.1%", "less than 0.1%", "0.1%", "0.3%", "2.5%"]
    # In Python too. The second deal's pick is right, so it isn't a miss.
    truth = np.array([[1_040_000, 1_065_000], [500, 400]])
    dollars, percents = miss_sizes(np.array([0, 0]), truth, np.array([1_000_000, 300]))
    assert (dollars.tolist(), percents.tolist()) == ([25_000], [2.5])


def test_typical_miss_matches_a_fresh_calculation_from_the_test_deals():
    saved, fresh = json.loads(MISSES.read_text()), measure_misses()
    assert saved.keys() == fresh.keys()
    for key, value in saved.items():
        assert fresh[key] == pytest.approx(value, abs=1 if "dollars" in key else 0.001), key
    # It must agree with the Phase 5 results, which count right picks as $0.
    results = json.loads((FOLDER / "models" / "test_results.json").read_text())
    phase_5 = results["Random deals"]["models"]["nnue_run1"]
    wrong_rate = saved["wrong_picks"] / saved["deals"]
    assert 100 * (1 - wrong_rate) == pytest.approx(phase_5["right"])
    assert wrong_rate * saved["average_dollars"] == pytest.approx(phase_5["given_up"])


def test_links():
    """Remove the last check, and add the link, once this project's repository is public."""
    text = "".join(file.read_text(encoding="utf-8") for file in DOCS.iterdir())
    assert 'href="https://4zr19.github.io/vc-deal-engine/"' in text
    assert "vc-deal-nnue-engine" not in text


def test_page_numbers_come_from_the_saved_results():
    """The saved file must be up to date with the network and the results."""
    assert json.loads(SITE_DATA.read_text()) == json.loads(json.dumps(site_data()))


def test_every_number_in_the_text_is_filled_in_from_the_results():
    wanted = set(re.findall(r'data-fact="(\w+)"', (DOCS / "index.html").read_text(encoding="utf-8")))
    script = (
        "import {facts} from './docs/results.js'; import {readFileSync} from 'node:fs';"
        "console.log(JSON.stringify(facts(JSON.parse(readFileSync('docs/site_data.json','utf8')))))"
    )
    run = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True, text=True, encoding="utf-8", cwd=FOLDER, timeout=60,
    )
    assert run.returncode == 0, run.stderr
    found = json.loads(run.stdout)
    assert wanted == found.keys()
    # These are the numbers in the README.
    assert found["investorError"] == "$14,216"
    assert found["foundersError"] == "$18,794"
    assert (found["right"], found["ruleRight"]) == ("96.9%", "84.1%")
    assert (found["typicalRight"], found["typicalRuleRight"]) == ("99.8%", "99.9%")
    assert found["timesFaster"] == "4.5"


def test_page_uses_no_outside_files():
    for file in DOCS.iterdir():
        text = file.read_text(encoding="utf-8")
        assert not re.search(r'(src|import|from|url\(|fetch\()\s*=?\s*["\'(]?\s*(https?:)?//', text), file.name
