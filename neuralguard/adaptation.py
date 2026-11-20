
"""Low-rank adaptation and aligned task-vector merging."""
from copy import deepcopy

import torch
from torch import nn


class LowRankLinear(nn.Module):
    def __init__(self, original, rank):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, rank, bias=False)
        self.up = nn.Linear(rank, original.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, features):
        return self.original(features) + self.up(self.down(features))


def add_adapters(base, rank=4):
    model = deepcopy(base).requires_grad_(False)
    for layer in model.layers:
        for name in ("self_lin", "in_lin", "out_lin"):
            setattr(layer, name, LowRankLinear(getattr(layer, name), rank))
    model.head[-1].requires_grad_(True)
    return model


@torch.no_grad()
def fold_adapters(adapted, base):
    """Convert the adapter model to the original checkpoint format."""
    folded = deepcopy(base)
    folded.head.load_state_dict(adapted.head.state_dict())
    for target, source in zip(folded.layers, adapted.layers):
        for name in ("self_lin", "in_lin", "out_lin"):
            original = getattr(target, name)
            adapter = getattr(source, name)
            original.weight.add_(adapter.up.weight @ adapter.down.weight)
    return folded


def merge_ties(vectors, density=0.5):
    """Trim globally, choose each coordinate's sign, then average agreeing updates."""
    keys = list(vectors[0])
    flat = torch.stack([torch.cat([vector[key].flatten() for key in keys])
                        for vector in vectors])
    keep = max(1, round(density * flat.shape[1]))
    positions = flat.abs().topk(keep, dim=1).indices
    trimmed = torch.zeros_like(flat).scatter_(1, positions, flat.gather(1, positions))
    direction = trimmed.sum(dim=0).sign()
    agree = (trimmed.sign() == direction) & (trimmed != 0)
    merged = (trimmed * agree).sum(dim=0) / agree.sum(dim=0).clamp_min(1)
    pieces = merged.split([vectors[0][key].numel() for key in keys])
    return {key: part.reshape_as(vectors[0][key]) for key, part in zip(keys, pieces)}
