"""The optimized simulator, the measurements and the speed comparison."""

import json

import numpy as np
import pytest

import evaluate
import speed
from dataset import load_set
from deal import MILLION, Deal, deal_from_positions
from evaluate import (
    changed_deals,
    investor_after_changes,
    judge_picks,
    measure,
    measure_set,
    worst_one_percent,
)
from exits import fixed_exits
from fast_simulator import FastSimulator
from scoring import one_value_per_deal
from simulator import average_payouts
from test_payout import HAND_WORKED

EXITS = fixed_exits()
SIMULATOR = FastSimulator()


def random_positions(count, seed):
    return np.random.default_rng(seed).integers(0, 10, (count, 8))


# --- The optimized simulator ---


@pytest.mark.parametrize("exit_value, terms, investor, founders, later", HAND_WORKED)
def test_optimized_simulator_on_the_hand_worked_examples(exit_value, terms, investor, founders, later):
    deal = Deal(investment=2 * MILLION, pre_money=8 * MILLION, preference=1, **terms)
    payouts = FastSimulator([exit_value * MILLION]).average_payouts(
        deal.investment,
        deal.pre_money,
        deal.preference,
        deal.extra_participation_cap,
        deal.dividend,
        deal.years,
        deal.dilution,
        deal.owed_first,
    )
    assert payouts == pytest.approx([x * MILLION for x in (investor, founders, later)], abs=0.01)


def test_optimized_simulator_matches_phase_1_one_deal_at_a_time():
    for deal in random_positions(1_000, seed=0).tolist():
        assert SIMULATOR.score(deal) == pytest.approx(
            average_payouts(deal_from_positions(deal), EXITS), abs=0.01
        )


@pytest.mark.parametrize("name", ["random_train", "random_validation", "typical_validation"])
def test_optimized_simulator_matches_every_saved_payout(name):
    positions, payouts = load_set(name)
    np.testing.assert_allclose(SIMULATOR.score_many(positions), payouts, rtol=0, atol=0.01)


# --- The measurements, checked by hand ---


def test_worst_one_percent():
    # Errors 1 to 200: the worst 1% are 199 and 200. Doubled in the second column.
    errors = np.arange(1, 201)
    np.random.default_rng(0).shuffle(errors)
    assert worst_one_percent(np.column_stack([errors, 2 * errors])).tolist() == [199.5, 399]


def test_one_value_per_deal():
    # The first two are twins (years don't matter without a dividend).
    positions = [[4, 3, 2, 0, 0, 0, 0, 0], [4, 3, 2, 0, 0, 9, 0, 0], [0, 3, 2, 0, 0, 0, 0, 0]]
    assert sorted(one_value_per_deal(np.array([10.0, 20.0, 60.0]), positions)) == [15, 60]


def test_picks_are_judged_correctly():
    truth = np.array([[5, 7, 7.005, -np.inf]] * 3)
    right, cost = judge_picks(np.array([0, 1, 2]), truth)
    assert right.tolist() == [False, True, True]  # 7 ties with 7.005: within one cent
    assert cost == pytest.approx([2.005, 0.005, 0])


def test_changes_move_one_setting_in_the_investors_favor():
    after, possible = changed_deals([[4, 3, 2, 0, 0, 4, 1, 1], [4, 0, 9, 3, 9, 4, 1, 1]])
    assert after[0].tolist() == [
        [4, 2, 2, 0, 0, 4, 1, 1],  # pre-money down
        [4, 3, 3, 0, 0, 4, 1, 1],  # preference up
        [4, 3, 2, 1, 0, 4, 1, 1],  # cap up
        [4, 3, 2, 0, 1, 4, 1, 1],  # dividend up
    ]
    assert possible.tolist() == [[True] * 4, [False, False, True, False]]


def test_true_best_changes_match_the_phase_1_simulator():
    positions = random_positions(100, seed=1)
    after, possible = changed_deals(positions)
    truth = investor_after_changes(SIMULATOR.score_many, positions)
    for i in range(100):
        for j in range(4):
            if possible[i, j]:
                slow = average_payouts(deal_from_positions(after[i, j].tolist()), EXITS).investor
                assert truth[i, j] == pytest.approx(slow, abs=0.01)
            else:
                assert truth[i, j] == -np.inf


@pytest.mark.parametrize("each_once", [False, True])
def test_a_perfect_model_gets_perfect_scores(monkeypatch, each_once):
    monkeypatch.setattr(evaluate, "active_inputs", lambda deals: deals)
    monkeypatch.setattr(evaluate, "predict", lambda model, deals: SIMULATOR.score_many(deals))
    positions = random_positions(2_000, seed=2)
    result = measure_set({"m": None}, positions, SIMULATOR.score_many(positions), [], each_once)["models"]["m"]
    assert result["average_error"] == pytest.approx([0, 0], abs=0.01)
    assert result["worst_one_percent"] == pytest.approx([0, 0], abs=0.01)
    assert (result["right"], result["right_on_hard"], result["given_up"]) == (100, 100, 0)


def test_a_model_that_learned_nothing_scores_like_the_one_line_rule(monkeypatch):
    """If every estimate is the same, the pick is the first possible change."""
    monkeypatch.setattr(evaluate, "active_inputs", lambda deals: deals)
    monkeypatch.setattr(evaluate, "predict", lambda model, deals: np.ones((len(deals), 3)))
    positions = random_positions(2_000, seed=3)
    result = measure_set({"m": None}, positions, np.ones((2_000, 3)), [], False)["models"]
    assert result["one_line_rule"]["right_on_hard"] == 0
    for key, value in result["one_line_rule"].items():
        assert result["m"][key] == value


# --- Speed: nothing is fast because it is wrong ---


@pytest.mark.parametrize("jobs", [speed.ONE_DEAL, speed.ALL_CHANGES, speed.CHAIN])
def test_every_timed_method_gives_the_right_answers(jobs):
    deals = random_positions(50, seed=4).tolist()
    steps = speed.walk(deals)

    def answers(function):
        found = function(deals[0], steps) if jobs is speed.CHAIN else [function(deal) for deal in deals]
        return np.concatenate([np.array(x).reshape(-1, 3) for x in found])

    exact = answers(jobs["Simulator, optimized"])
    network = answers(jobs["Network, full recalculation"])
    for name, function in jobs.items():
        if name.startswith("Simulator"):
            np.testing.assert_allclose(answers(function), exact, rtol=0, atol=0.01)
        else:
            np.testing.assert_allclose(answers(function), network, rtol=0, atol=10)
    assert np.abs(network - exact).mean() < 100_000  # and the network is close to the truth


def test_every_step_in_the_speed_chain_changes_the_deal():
    deals = random_positions(200, seed=5).tolist()
    current = {"pre_money": deals[0][1], "preference": deals[0][2]}
    current |= {"extra_participation_cap": deals[0][3], "dividend": deals[0][4]}
    for name, setting in speed.walk(deals):
        assert setting != current[name]
        current[name] = setting


# --- The test sets are opened once ---


def test_normal_runs_only_use_validation_deals(monkeypatch):
    asked = []
    monkeypatch.setattr(evaluate, "measure", lambda which: asked.append(which) or {})
    monkeypatch.setattr("sys.argv", ["evaluate.py"])
    evaluate.main()
    assert asked == ["validation"]


def test_opening_the_test_sets_twice_shows_the_saved_results(monkeypatch, tmp_path, capsys):
    asked = []
    monkeypatch.setattr(evaluate, "RESULTS", tmp_path / "results.json")
    monkeypatch.setattr(evaluate, "measure", lambda which: asked.append(which) or {})
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--test"])
    evaluate.main()
    evaluate.main()
    assert asked == ["test"]
    assert "already opened" in capsys.readouterr().out


def test_saved_test_results_match_when_recalculated():
    if not evaluate.RESULTS.exists():
        pytest.fail("Run evaluate.py --test first.")
    saved, again = json.loads(evaluate.RESULTS.read_text()), json.loads(json.dumps(measure("test")))
    assert saved.keys() == again.keys()
    for title in saved:
        for key in saved[title]:
            if key != "models":
                assert saved[title][key] == again[title][key]
        for name, scores in saved[title]["models"].items():
            for key, value in scores.items():
                assert again[title]["models"][name][key] == pytest.approx(value, abs=1)
