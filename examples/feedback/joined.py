"""One larger projection with separate activation and gating."""

import torch.nn.functional as F


def forward(x, w):
    left, right = F.linear(x, w).chunk(2, dim=-1)
    return F.silu(left) * right
