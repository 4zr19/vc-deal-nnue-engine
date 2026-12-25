"""The models and the training code. Run train.py first."""

import json

import numpy as np
import pytest
import torch

import train
from dataset import load_set
from exits import fixed_exits
from models import active_inputs, load_model, make_model, predict
from scoring import average_error, average_error_each_once, validation_errors, worst_ratio
from train import MODELS, best_run, solve_linear, train_network

NETWORKS = [f"{kind}_run{run}" for kind in ("small", "nnue") for run in (1, 2, 3)]


@pytest.fixture(scope="module")
def results():
    if not (MODELS / "results.json").exists():
        pytest.fail("Run train.py first.")
    return json.loads((MODELS / "results.json").read_text())


@pytest.fixture(scope="module")
def small_sets():
    """A tiny slice of the real data, so training takes seconds."""
    positions, payouts = load_set("random_train")
    return (positions[:4_000], payouts[:4_000]), (positions[4_000:5_000], payouts[4_000:5_000])


# --- Inputs and outputs ---


def test_each_deal_switches_on_one_input_per_term():
    positions = np.random.default_rng(0).integers(0, 10, (1_000, 8))
    inputs = active_inputs(positions).numpy()
    assert inputs.shape == (1_000, 8)
    assert (inputs // 10 == np.arange(8)).all()  # one per term
    assert (inputs % 10 == positions).all()  # the right setting


@pytest.mark.parametrize("kind", ["linear", "small", "nnue"])
def test_estimates_add_up_to_the_average_exit(kind):
    positions = np.random.default_rng(1).integers(0, 10, (1_000, 8))
    estimates = predict(make_model(kind), active_inputs(positions))
    assert estimates.shape == (1_000, 3)
    assert estimates.sum(axis=1) == pytest.approx(fixed_exits().mean(), rel=1e-12)


def test_the_first_layer_is_the_same_as_an_ordinary_layer_over_80_inputs():
    network = make_model("nnue")
    positions = np.random.default_rng(2).integers(0, 10, (50, 8))
    on_off = torch.zeros(50, 80).scatter_(1, active_inputs(positions), 1)
    ordinary = on_off @ network.first_weights.weight + network.first_start
    assert torch.allclose(network.first_layer(active_inputs(positions)), ordinary, atol=1e-5)


# --- Scoring, checked by hand ---


def test_errors_match_a_hand_worked_example():
    # Two copies of one deal and one other deal.
    positions = np.array([[4, 3, 2, 0, 0, 0, 0, 0], [4, 3, 2, 0, 0, 9, 0, 0], [0, 3, 2, 0, 0, 0, 0, 0]])
    truth = np.zeros((3, 3))
    estimates = np.array([[10, 0, 0], [20, 0, 0], [60, 30, 0]])
    # Counting repeats: (10 + 20 + 60) / 3 = 30 and (0 + 0 + 30) / 3 = 10
    assert average_error(estimates, truth).tolist() == [30, 10]
    # Each deal once: (15 + 60) / 2 = 37.5 and (0 + 30) / 2 = 15
    assert average_error_each_once(estimates, truth, positions).tolist() == [37.5, 15]


def test_worst_ratio_checks_all_four_comparisons():
    errors = {"random": [10, 20], "typical": [10, 20], "typical_each_once": [11, 36]}
    assert worst_ratio(errors) == pytest.approx(1.8)


# --- Training ---


def test_training_learns(small_sets, tmp_path):
    best = train_network("nnue", 1, *small_sets, tmp_path / "a.pt", "cpu", epochs=15, batch=128)
    assert best["error"] < best["history"][0] / 3


def test_stopping_and_resuming_gives_the_same_network(small_sets, tmp_path, monkeypatch):
    full = train_network("nnue", 1, *small_sets, tmp_path / "full.pt", "cpu", epochs=6, batch=128)

    real, calls = train.train_one_epoch, []

    def stops_in_the_fourth_epoch(*args):
        calls.append(1)
        real(*args)
        if len(calls) == 4:
            raise KeyboardInterrupt

    monkeypatch.setattr(train, "train_one_epoch", stops_in_the_fourth_epoch)
    with pytest.raises(KeyboardInterrupt):
        train_network("nnue", 1, *small_sets, tmp_path / "stopped.pt", "cpu", epochs=6, batch=128)
    monkeypatch.setattr(train, "train_one_epoch", real)
    assert torch.load(tmp_path / "stopped.pt")["epoch"] == 3

    resumed = train_network("nnue", 1, *small_sets, tmp_path / "stopped.pt", "cpu", epochs=6, batch=128)
    assert resumed["history"] == pytest.approx(full["history"], rel=1e-4)
    for name, weights in full["weights"].items():
        assert torch.allclose(weights, resumed["weights"][name], atol=1e-4)


def test_running_out_of_memory_halves_the_batch_and_continues(small_sets, tmp_path, monkeypatch, capsys):
    real = train.train_one_epoch

    def pretend_only_64_deals_fit(model, optimizer, inputs, targets, batch, *rest):
        if batch > 64:
            raise torch.OutOfMemoryError("pretend")
        real(model, optimizer, inputs, targets, batch, *rest)

    monkeypatch.setattr(train, "train_one_epoch", pretend_only_64_deals_fit)
    best = train_network("small", 1, *small_sets, tmp_path / "a.pt", "cpu", epochs=2, batch=256)
    assert best["batch"] == 64
    assert len(best["history"]) == 2
    message = capsys.readouterr().out
    assert "smaller batch size: 128" in message and "smaller batch size: 64" in message


def test_linear_model_is_the_best_possible(small_sets):
    """Least squares: moving any value in either direction makes the fit worse."""
    (positions, payouts), _ = small_sets
    model, inputs = solve_linear((positions, payouts)), active_inputs(positions)

    def squared_error():
        return ((predict(model, inputs)[:, :2] - payouts[:, :2]) ** 2).sum()

    best = squared_error()
    for i in (0, 23, 47, 79):
        for change in (0.05, -0.05):
            with torch.no_grad():
                model.values.weight[i, 0] += change
            assert squared_error() > best
            with torch.no_grad():
                model.values.weight[i, 0] -= change


def test_training_never_opens_a_test_set(monkeypatch):
    opened = []

    def record(name, *args, **kwargs):
        opened.append(name)
        assert not args and not kwargs  # never asks to unlock anything
        if len(opened) == 3:
            raise InterruptedError
        return None

    monkeypatch.setattr(train, "load_set", record)
    with pytest.raises(InterruptedError):
        train.main()
    assert opened == ["random_train", "random_validation", "typical_validation"]
    assert open(train.__file__, encoding="utf-8").read().count("load_set(") == 3


# --- The saved networks ---


@pytest.mark.parametrize("name", ["linear", *NETWORKS])
def test_saved_models_give_the_reported_errors(results, name):
    errors = validation_errors(
        load_model(MODELS / f"{name}.pt"), load_set("random_validation"), load_set("typical_validation")
    )
    for key, reported in results[name]["errors"].items():
        assert errors[key] == pytest.approx(reported, abs=1)  # within $1


@pytest.mark.parametrize("name", NETWORKS)
def test_saved_version_has_the_lowest_validation_error(results, name):
    history = results[name]["history"]
    assert len(history) == 100
    assert results[name]["epoch"] == int(np.argmin(history)) + 1
    assert np.mean(results[name]["errors"]["random"]) == pytest.approx(min(history), abs=1)


def test_the_best_run_is_the_one_with_the_lowest_random_error(results):
    for kind in ("small", "nnue"):
        errors = {n: sum(results[n]["errors"]["random"]) for n in NETWORKS if n.startswith(kind)}
        assert best_run(results, kind) == min(errors, key=errors.get)
