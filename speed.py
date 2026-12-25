"""Compare speeds on one CPU core.  Run:  python speed.py

Every method starts from the same thing: a deal's 8 positions.
"""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # must be set before importing NumPy

import ctypes
import json
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch

from dataset import load_set
from deal import deal_from_positions
from evaluate import CHANGES
from exits import fixed_exits
from fast_network import BEST_NETWORK, FastNetwork
from fast_simulator import FastSimulator
from models import active_inputs, load_model, predict
from simulator import average_payouts

RESULTS = Path(__file__).parent / "models" / "speed_results.json"
ROUNDS = 15
EXITS = fixed_exits()
SIMULATOR = FastSimulator()
NETWORK = FastNetwork()
TORCH_NETWORK = load_model(BEST_NETWORK)


def stay_on_one_core():
    """Tie this program to one processor core, so every method uses the same one."""
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << 2):
            raise OSError("Could not choose a processor core.")
    torch.set_num_threads(1)


# --- Scoring one new deal ---


def simulator_phase_1(deal):
    return average_payouts(deal_from_positions(deal), EXITS)


def simulator_optimized(deal):
    return SIMULATOR.score(deal)


def network_full(deal):
    NETWORK.set_deal(deal)
    return NETWORK.estimate()


# --- Scoring every possible change to a deal ---


def possible_changes(deal):
    for name, term, step in CHANGES:
        if 0 <= deal[term] + step <= 9:
            yield name, term, deal[term] + step


def changes_with(score_one):
    def score_changes(deal):
        results = []
        for _, term, setting in possible_changes(deal):
            changed = list(deal)
            changed[term] = setting
            results.append(score_one(changed))
        return results

    return score_changes


def changes_network_fast(deal):
    """Calculate the first layer once, then use a fast update for each change."""
    NETWORK.set_deal(deal)
    return [NETWORK.try_change(name, setting) for name, _, setting in possible_changes(deal)]


# --- One change after another ---


def walk(deals):
    """Turn deals into a starting deal and a chain of steps that each change one term."""
    current, steps = list(deals[0]), []
    for i, deal in enumerate(deals):
        name, term, _ = CHANGES[i % len(CHANGES)]
        current[term] = (current[term] + 1 + deal[term] % 9) % 10  # always a new setting
        steps.append((name, current[term]))
    return steps


def chain_network_fast(start, steps):
    NETWORK.set_deal(start)
    results = []
    for name, setting in steps:
        NETWORK.change(name, setting)
        results.append(NETWORK.estimate())
    return results


def chain_with(score_one):
    places = {name: term for name, term, _ in CHANGES}

    def score_chain(start, steps):
        deal, results = list(start), []
        for name, setting in steps:
            deal[places[name]] = setting
            results.append(score_one(deal))
        return results

    return score_chain


ONE_DEAL = {
    "Simulator, Phase 1": simulator_phase_1,
    "Simulator, optimized": simulator_optimized,
    "Network, full recalculation": network_full,
}
CHAIN = {
    "Simulator, optimized": chain_with(simulator_optimized),
    "Network, full recalculation": chain_with(network_full),
    "Network, fast updates": chain_network_fast,
}
ALL_CHANGES = {
    "Simulator, optimized": changes_with(simulator_optimized),
    "Network, full recalculation": changes_with(network_full),
    "Network, fast updates": changes_network_fast,
}
MANY = {
    "Simulator, optimized": lambda positions, inputs: SIMULATOR.score_many(positions),
    "Network, full recalculation": lambda positions, inputs: predict(TORCH_NETWORK, inputs),
}


def compare(jobs, rounds=ROUNDS):
    """Time each job in turn, several times. Returns the middle time per deal.

    jobs is {name: (function, number of deals it scores)}. Times are in
    millionths of a second.
    """
    times = {name: [] for name in jobs}
    for _ in range(rounds):
        for name, (job, deals) in jobs.items():
            started = time.perf_counter()
            job()
            times[name].append((time.perf_counter() - started) / deals * 1e6)
    return {name: median(values) for name, values in times.items()}


def main():
    stay_on_one_core()
    positions = load_set("random_validation")[0].astype(np.int64)
    inputs = active_inputs(positions)
    deals = positions[:1_000].tolist()
    steps = walk(deals)

    def repeat(function, amount):
        return (lambda: [function(deal) for deal in deals[:amount]]), amount

    results = {
        "One new deal": compare(
            {name: repeat(f, 50 if "Phase 1" in name else 1_000) for name, f in ONE_DEAL.items()}
        ),
        "One change after another, per deal": compare(
            {name: ((lambda f=f: f(deals[0], steps)), len(steps)) for name, f in CHAIN.items()}
        ),
        "All possible changes to a deal, per starting deal": compare(
            {name: repeat(f, 1_000) for name, f in ALL_CHANGES.items()}
        ),
        "50,000 deals at once, per deal": compare(
            {name: ((lambda f=f: f(positions, inputs)), len(positions)) for name, f in MANY.items()}
        ),
    }
    RESULTS.write_text(json.dumps(results, indent=1))
    print("Middle of", ROUNDS, "runs on one CPU core, in millionths of a second")
    for title, times in results.items():
        fastest = min(times.values())
        print(f"\n{title}")
        for name, value in times.items():
            print(f"  {name:<30}{value:>9.2f}   {value / fastest:>5.1f}x the fastest")


if __name__ == "__main__":
    main()
