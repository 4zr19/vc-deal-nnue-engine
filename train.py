"""Train the baselines and the NNUE-style network.  Run:  python train.py

Press Ctrl+C to stop. Run it again to continue from the last finished epoch.
Only training and validation deals are used. The test sets stay locked.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dataset import load_set
from models import MILLION, active_inputs, make_model, predict
from scoring import CLEARLY_WORSE, average_error, validation_errors, worst_ratio

FOLDER = Path(__file__).parent
MODELS = FOLDER / "models"
CHECKPOINTS = FOLDER / "checkpoints"

EPOCHS = 100
BATCH = 2_048
TOP_RATE = 0.002  # the largest size of each nudge to the weights
RUNS = 3
CPU_THREADS = 4  # leaves the rest of the processor free


def nudge_size(progress):
    """Grow for the first 10% of training, then shrink smoothly to almost nothing."""
    if progress < 0.1:
        return TOP_RATE * (0.05 + 0.95 * progress / 0.1)
    return TOP_RATE * 0.5 * (1 + math.cos(math.pi * (progress - 0.1) / 0.9))


def save_safely(contents, path):
    """Write to a temporary file first, so stopping can't leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(contents, temporary)
    os.replace(temporary, path)


def copy_weights(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


class Progress:
    """A progress bar for all runs together."""

    def __init__(self, total):
        self.total, self.done, self.trained, self.started = total, 0, 0, time.perf_counter()

    def skip(self, epochs):
        self.done += epochs

    def finished_epoch(self, label, error):
        self.done += 1
        self.trained += 1
        left = (time.perf_counter() - self.started) / self.trained * (self.total - self.done)
        bar = "#" * int(30 * self.done / self.total)
        print(
            f"\r[{bar:<30}] {self.done / self.total:4.0%}  {label}  "
            f"error ${error / 1000:,.1f}K  {int(left // 60)}m {int(left % 60):02d}s left   ",
            end="",
            flush=True,
        )


def train_one_epoch(model, optimizer, inputs, targets, batch, epoch, epochs, seed):
    """Show the network every training deal once, in a new random order."""
    order = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(seed * 100_000 + epoch))
    order = order.to(inputs.device)
    inputs, targets = inputs[order], targets[order]
    model.train()
    for start in range(0, len(inputs), batch):
        for group in optimizer.param_groups:
            group["lr"] = nudge_size((epoch + start / len(inputs)) / epochs)
        misses = (model(inputs[start : start + batch]) - targets[start : start + batch]) / model.spread
        optimizer.zero_grad()
        (misses**2).mean().backward()
        optimizer.step()


def train_network(kind, seed, train_set, validation_set, checkpoint, device, epochs=EPOCHS, batch=BATCH, progress=None):
    """Train one network and return its best version.

    The state is saved after every epoch, so a stopped run can continue.
    """
    inputs = active_inputs(train_set[0]).to(device)
    targets = torch.tensor(train_set[1][:, :2] / MILLION, dtype=torch.float32, device=device)
    check_inputs = active_inputs(validation_set[0]).to(device)

    torch.manual_seed(seed)
    model = make_model(kind)
    model.average.copy_(targets.mean(dim=0))
    model.spread.copy_(targets.std(dim=0))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), fused=device == "cuda")

    def fresh_state(epoch, history, best):
        return {
            "plan": plan,
            "batch": batch,
            "epoch": epoch,
            "weights": copy_weights(model),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "best": best,
        }

    plan = {"kind": kind, "seed": seed, "epochs": epochs, "first_batch": batch, "deals": len(inputs)}
    state = torch.load(checkpoint, map_location=device) if checkpoint.exists() else None
    if state is None or state["plan"] != plan:
        state = fresh_state(0, [], {"error": math.inf})
        save_safely(state, checkpoint)
    elif progress:
        progress.skip(state["epoch"])

    model.load_state_dict(state["weights"])
    optimizer.load_state_dict(state["optimizer"])
    batch, epoch, history, best = state["batch"], state["epoch"], state["history"], state["best"]

    while epoch < epochs:
        try:
            train_one_epoch(model, optimizer, inputs, targets, batch, epoch, epochs, seed)
        except torch.OutOfMemoryError:
            if batch == 1:
                raise
            batch //= 2
            print(f"\nThe GPU ran out of memory. Using a smaller batch size: {batch}.")
            torch.cuda.empty_cache()
            # Go back to the start of this epoch.
            saved = torch.load(checkpoint, map_location=device)
            model.load_state_dict(saved["weights"])
            optimizer.load_state_dict(saved["optimizer"])
            continue

        model.eval()
        error = float(average_error(predict(model, check_inputs), validation_set[1]).mean())
        epoch += 1
        history = [*history, error]
        if error < best["error"]:
            best = {"error": error, "epoch": epoch, "weights": copy_weights(model)}
        save_safely(fresh_state(epoch, history, best), checkpoint)
        if progress:
            progress.finished_epoch(f"{kind} run {seed}, epoch {epoch}/{epochs}", error)

    return {"kind": kind, "seed": seed, "batch": batch, "history": history, **best}


def solve_linear(train_set):
    """Calculate the best linear model directly (least squares)."""
    on = np.zeros((len(train_set[0]), 81))
    np.put_along_axis(on, active_inputs(train_set[0]).numpy(), 1, axis=1)
    on[:, 80] = 1  # the starting value
    answer = np.linalg.pinv(on.T @ on) @ (on.T @ (train_set[1][:, :2] / MILLION))
    model = make_model("linear")
    model.load_state_dict(
        {
            "start": torch.tensor(answer[80], dtype=torch.float32),
            "values.weight": torch.tensor(answer[:80], dtype=torch.float32),
        }
    )
    return model


def print_results(results):
    print("\nAverage validation error in $ thousands, investor / founders")
    print(f"{'Model':<16}{'Best epoch':>11}{'Random':>17}{'Typical, repeats':>19}{'Typical, once':>17}{'Ratio':>8}")
    for name, result in results.items():
        cells = [
            f"{result['errors'][key][0] / 1000:,.1f} / {result['errors'][key][1] / 1000:,.1f}"
            for key in ("random", "typical", "typical_each_once")
        ]
        print(
            f"{name:<16}{result['epoch'] or '-':>11}{cells[0]:>17}{cells[1]:>19}{cells[2]:>17}"
            f"{worst_ratio(result['errors']):>8.2f}"
        )
    print("Ratio = the worst typical error divided by the random error.")


def best_run(results, kind):
    """The run with the lowest random validation error."""
    names = [name for name in results if results[name]["kind"] == kind]
    return min(names, key=lambda name: sum(results[name]["errors"]["random"]))


def main():
    torch.set_num_threads(CPU_THREADS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on: {torch.cuda.get_device_name(0) if device == 'cuda' else 'the CPU'}")
    train_set = load_set("random_train")
    random_set = load_set("random_validation")
    typical_set = load_set("typical_validation")

    linear = solve_linear(train_set)
    save_safely({"kind": "linear", "weights": linear.state_dict()}, MODELS / "linear.pt")
    results = {
        "linear": {"kind": "linear", "epoch": None, "errors": validation_errors(linear, random_set, typical_set)}
    }

    progress = Progress(2 * RUNS * EPOCHS)
    try:
        for kind in ("small", "nnue"):
            for run in range(1, RUNS + 1):
                name = f"{kind}_run{run}"
                best = train_network(
                    kind, run, train_set, random_set, CHECKPOINTS / f"{name}.pt", device, progress=progress
                )
                save_safely({"kind": kind, "weights": best["weights"]}, MODELS / f"{name}.pt")
                model = make_model(kind)
                model.load_state_dict(best["weights"])
                results[name] = {
                    "kind": kind,
                    "epoch": best["epoch"],
                    "batch": best["batch"],
                    "errors": validation_errors(model.eval(), random_set, typical_set),
                    "history": best["history"],
                }
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue.")
        sys.exit(1)

    (MODELS / "results.json").write_text(json.dumps(results, indent=1))
    print_results(results)
    print(f"\nBest small network: {best_run(results, 'small')}")
    chosen = best_run(results, "nnue")
    ratio = worst_ratio(results[chosen]["errors"])
    print(f"Best NNUE-style network: {chosen}")
    if ratio > CLEARLY_WORSE:
        print(f"STOP: typical deals are clearly worse ({ratio:.2f} times the random error).")
    else:
        print(f"Typical deals are not clearly worse: {ratio:.2f} times, under the {CLEARLY_WORSE} limit.")


if __name__ == "__main__":
    main()
