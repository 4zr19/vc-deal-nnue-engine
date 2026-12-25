"""Build the random and typical deal sets.  Run:  python build_data.py

Press Ctrl+C to stop. Run it again to continue where it left off.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dataset import DATA_FOLDER, SET_NAMES
from deal import SETTINGS, deal_from_positions
from exits import fixed_exits
from simulator import average_payouts
from twins import twin_keys
from typical_deals import LARGEST_ALLOWED_GAP, largest_gap, print_comparison, typical_sets

SEED = 2024
TRAIN, VALIDATION, TEST = 400_000, 50_000, 50_000
CHUNK = 5_000  # deals scored between saves
# Leave plenty of the processor free for other work.
WORKERS = max(1, min(6, (os.cpu_count() or 1) - 4))


def pick_random_deals(count, reserved_keys, rng):
    """Pick different random deals, skipping twins of the typical deals.

    Returns the deals and how many clashing ones were replaced.
    """
    spare = 20_000
    numbers = rng.choice(10 ** len(SETTINGS), count + spare, replace=False)
    # The 8 digits of each number are the 8 positions.
    positions = numbers[:, None] // 10 ** np.arange(len(SETTINGS)) % 10
    allowed = np.flatnonzero(~np.isin(twin_keys(positions), reserved_keys))
    if len(allowed) < count:
        raise RuntimeError("Too many clashes. Increase spare.")
    kept = allowed[:count]
    replaced = int(kept[-1]) + 1 - count
    return positions[kept], replaced


def split_random_deals(positions, sizes, rng):
    """Deal shuffled groups of twins into sets of exactly the given sizes."""
    _, group, group_size = np.unique(twin_keys(positions), return_inverse=True, return_counts=True)
    room = list(sizes)
    set_of_group = np.empty(len(group_size), dtype=int)
    for g in rng.permutation(len(group_size)):
        # Use the first set that has room for the whole group.
        chosen = next((s for s, left in enumerate(room) if left >= group_size[g]), None)
        if chosen is None:
            raise RuntimeError("A group of twins did not fit in any set.")
        set_of_group[g] = chosen
        room[chosen] -= group_size[g]
    return [positions[set_of_group[group] == s] for s in range(len(sizes))]


def pick_all_deals(seed=SEED, sizes=(TRAIN, VALIDATION, TEST)):
    """Choose the deals in all five sets. Returns ({name: positions}, replaced)."""
    typical_validation, typical_test = typical_sets(seed)
    reserved = twin_keys(np.concatenate([typical_validation, typical_test]))
    rng = np.random.default_rng(seed + 1)
    random_deals, replaced = pick_random_deals(sum(sizes), reserved, rng)
    # Fill the small sets first, so the large training set absorbs the leftovers.
    test, validation, train = split_random_deals(random_deals, sizes[::-1], rng)
    parts = (train, validation, test, typical_validation, typical_test)
    return {name: part.astype(np.uint8) for name, part in zip(SET_NAMES, parts)}, replaced


def score_deals(positions):
    exits = fixed_exits()
    return np.array([average_payouts(deal_from_positions(p), exits) for p in positions.tolist()])


def save_safely(path, **arrays):
    """Write to a temporary file first, so stopping can't leave half a file."""
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as file:
        np.savez(file, **arrays)
    os.replace(temporary, path)


def is_scored(path, positions):
    """True if this chunk was saved for exactly these deals."""
    if not path.exists():
        return False
    with np.load(path) as saved:
        return np.array_equal(saved["positions"], positions)


def score_chunk(task):
    path, positions = task
    save_safely(path, positions=positions, payouts=score_deals(positions))
    return len(positions)


def show_progress(done, total, done_before, started):
    newly_done = done - done_before
    if newly_done < 3 * WORKERS * CHUNK and done < total:
        time_left = "estimating time"  # the first few chunks give a poor estimate
    else:
        seconds = (time.perf_counter() - started) / newly_done * (total - done)
        time_left = f"{seconds:.0f}s left"
    bar = "#" * int(30 * done / total)
    print(f"\r[{bar:<30}] {done / total:4.0%}  {done:,}/{total:,} deals  {time_left:<16}", end="", flush=True)


def score_all(positions, chunk_folder, chunk=CHUNK, workers=WORKERS):
    """Score every deal, saving each chunk. Chunks that are already saved are kept."""
    chunk_folder = Path(chunk_folder)
    chunk_folder.mkdir(parents=True, exist_ok=True)
    tasks = [
        (chunk_folder / f"{start // chunk:04d}.npz", positions[start : start + chunk])
        for start in range(0, len(positions), chunk)
    ]
    to_do = [task for task in tasks if not is_scored(*task)]
    done = done_before = len(positions) - sum(len(p) for _, p in to_do)
    if done_before:
        print(f"Resuming: {done_before:,} deals were already scored.")

    started = time.perf_counter()
    if to_do:
        with ProcessPoolExecutor(workers) as pool:
            try:
                for count in pool.map(score_chunk, to_do):
                    done += count
                    show_progress(done, len(positions), done_before, started)
            except KeyboardInterrupt:
                pool.shutdown(cancel_futures=True)
                print("\nStopped. Run the same command again to continue.")
                sys.exit(1)
        print(f"\nScored in {time.perf_counter() - started:.0f} seconds with {workers} workers.")

    payouts = []
    for path, _ in tasks:
        with np.load(path) as saved:
            payouts.append(saved["payouts"])
    return np.concatenate(payouts)


def main():
    print("Picking deals...")
    sets, replaced = pick_all_deals()
    print_comparison(sets["typical_validation"], sets["typical_test"])
    gap = max(largest_gap(sets["typical_validation"]), largest_gap(sets["typical_test"]))
    if gap > LARGEST_ALLOWED_GAP:
        sys.exit(f"\nSTOPPED before scoring: a setting is off by {gap:.1f} percentage points.")
    print(f"\nRandom deals replaced because they matched a typical deal: {replaced}")

    print(f"\nScoring {sum(map(len, sets.values())):,} deals...")
    payouts = score_all(np.concatenate(list(sets.values())), DATA_FOLDER / "chunks")

    print("\nSaved:")
    start = 0
    for name, positions in sets.items():
        part = payouts[start : start + len(positions)]
        start += len(positions)
        save_safely(DATA_FOLDER / f"{name}.npz", positions=positions, payouts=part)
        # Say nothing about the payouts in the test sets.
        print(f"  {name}.npz: {len(positions):,} deals")


if __name__ == "__main__":
    main()
