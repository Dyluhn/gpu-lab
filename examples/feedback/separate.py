"""Two independent projections on the same input."""

import torch.nn.functional as F


def forward(x, w):
    left, right = w.chunk(2, dim=0)
    return F.silu(F.linear(x, left)) * F.linear(x, right)
