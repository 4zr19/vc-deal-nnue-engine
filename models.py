"""The three models. Each one estimates a deal's average payouts.

All of them use the same 80 on/off inputs: 8 terms with 10 settings each. A deal
switches on exactly 8 inputs, one per term.
"""

import numpy as np
import torch
from torch import nn

from exits import fixed_exits

MILLION = 1_000_000
AVERAGE_EXIT = float(fixed_exits().mean())


def active_inputs(positions):
    """Return which 8 of the 80 inputs are on for each deal.

    Inputs 0-9 are the investment settings, 10-19 the pre-money settings, and so on.
    """
    return torch.as_tensor(np.asarray(positions).astype(np.int64) + 10 * np.arange(8))


class LinearModel(nn.Module):
    """Give every setting a fixed value and add up the 8 that are on."""

    def __init__(self):
        super().__init__()
        self.values = nn.EmbeddingBag(80, 2, mode="sum")
        self.start = nn.Parameter(torch.zeros(2))

    def forward(self, inputs):
        """Return investor and founder payouts, in millions of dollars."""
        return self.start + self.values(inputs)


class PayoutNetwork(nn.Module):
    """A first layer over the 80 inputs, followed by ordinary layers.

    Only 8 inputs are on, so the first layer just adds up 8 rows of weights. In
    Phase 4 this sum is updated instead of recalculated.
    """

    def __init__(self, widths, clipped):
        super().__init__()
        self.clipped = clipped
        self.first_weights = nn.EmbeddingBag(80, widths[0], mode="sum")
        self.first_start = nn.Parameter(torch.full((widths[0],), 0.25 if clipped else 0.0))
        nn.init.normal_(self.first_weights.weight, std=0.15)
        self.middle = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths, widths[1:]))
        self.last = nn.Linear(widths[-1], 2)
        # Fixed numbers that turn the network's output into millions of dollars.
        self.register_buffer("average", torch.zeros(2))
        self.register_buffer("spread", torch.ones(2))

    def switch(self, x):
        """NNUE networks keep values between 0 and 1. Normal ones only remove negatives."""
        return x.clamp(0, 1) if self.clipped else x.relu()

    def first_layer(self, inputs):
        return self.first_start + self.first_weights(inputs)

    def later_layers(self, first):
        x = self.switch(first)
        for layer in self.middle:
            x = self.switch(layer(x))
        return self.last(x) * self.spread + self.average

    def forward(self, inputs):
        """Return investor and founder payouts, in millions of dollars."""
        return self.later_layers(self.first_layer(inputs))


def make_model(kind):
    if kind == "linear":
        return LinearModel()
    if kind == "small":
        return PayoutNetwork((64, 64), clipped=False)
    if kind == "nnue":
        return PayoutNetwork((256, 32, 32), clipped=True)
    raise ValueError(f"Unknown model: {kind}")


@torch.no_grad()
def predict(model, inputs, batch=10_000):
    """Return investor, founder and later-investor payouts in dollars.

    Later investors get the rest of the average exit, so the three always add up.
    """
    parts = [model(inputs[i : i + batch]) for i in range(0, len(inputs), batch)]
    two = torch.cat(parts).double().cpu().numpy() * MILLION
    return np.column_stack([two, AVERAGE_EXIT - two.sum(axis=1)])


def load_model(path):
    saved = torch.load(path, map_location="cpu")
    model = make_model(saved["kind"])
    model.load_state_dict(saved["weights"])
    return model.eval()
