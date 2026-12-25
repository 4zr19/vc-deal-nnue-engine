"""The 10,000 fixed exits that every deal is scored on.

The numbers are copied from the "normal" scenario in the vc-deal-engine project
(A7). Its sources and its own assumptions are described there. They are not new
research.

The exits are not random. We take 10,000 evenly spaced points from the
distribution, so the list has no lucky or unlucky draws.
"""

import numpy as np

from deal import MILLION

NUMBER_OF_EXITS = 10_000

SHARE_WORTH_ZERO = 0.64 * 0.62  # 64% of companies sell for under $2M; 62% of those for $0
SHARE_LOSING = 0.64
LOSING_HIGHEST = 2 * MILLION

# Share of companies, lowest exit, highest exit. Smaller exits are more likely.
WINNING_RANGES = (
    (0.18, 2 * MILLION, 30 * MILLION),
    (0.06, 30 * MILLION, 50 * MILLION),
    (0.07, 50 * MILLION, 100 * MILLION),
    (0.03, 100 * MILLION, 200 * MILLION),
)

# The last 2% follow a power law: a few exits are far bigger than the rest.
TOP_SHARE = 0.02
TOP_LOWEST = 200 * MILLION
TOP_HIGHEST = 5_000 * MILLION
POWER = 1.3


def exit_at(rank):
    """Return the exit at a rank from 0 (worst company) to 1 (best company)."""
    if rank < SHARE_WORTH_ZERO:
        return 0.0
    if rank < SHARE_LOSING:
        return LOSING_HIGHEST * (rank - SHARE_WORTH_ZERO) / (SHARE_LOSING - SHARE_WORTH_ZERO)

    rank -= SHARE_LOSING
    for share, lowest, highest in WINNING_RANGES:
        if rank < share:
            return lowest * (highest / lowest) ** (rank / share)
        rank -= share

    position = min(rank / TOP_SHARE, 1.0)
    chance_above_highest = (TOP_LOWEST / TOP_HIGHEST) ** POWER
    return TOP_LOWEST * (1 - position * (1 - chance_above_highest)) ** (-1 / POWER)


def fixed_exits(count=NUMBER_OF_EXITS):
    """Return evenly spaced exits, from smallest to largest."""
    return np.array([exit_at((i + 0.5) / count) for i in range(count)])
