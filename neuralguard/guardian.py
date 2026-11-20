
"""Audit weight updates as graphs of parameter tensors."""
import torch
from torch import nn


def describe_update(base, candidate):
    """One node per tensor, with statistics relative to the approved base."""
    nodes = []
    for name, tensor in base.items():
        delta = (candidate[name] - tensor).float().flatten()
        reference = tensor.float().flatten()
        scale = reference.square().mean().sqrt().clamp_min(0.005)
        ratio = delta / scale
        nodes.append(torch.stack([
            ratio.mean(), ratio.abs().mean(), ratio.square().mean().sqrt(),
            ratio.abs().max(), ratio.abs().median(),
            nn.functional.cosine_similarity(reference, reference + delta, dim=0),
        ]))
    return torch.stack(nodes)


def parameter_adjacency(names):
    """Connect each layer's tensors and the tensors in consecutive stages."""
    stages = []
    for name in names:
        parts = name.split(".")
        stages.append(int(parts[1]) if parts[0] == "layers" else 100 + int(parts[1]))
    indices = {value: index for index, value in enumerate(sorted(set(stages)))}
    ranks = torch.tensor([indices[s] for s in stages])
    adjacent = ((ranks[:, None] - ranks).abs() <= 1).float()
    return adjacent / adjacent.sum(dim=-1, keepdim=True)


class WeightGuardian(nn.Module):
    def __init__(self, adjacency, features=6):
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        self.input = nn.Linear(features, 24)
        self.message = nn.Linear(48, 24)
        self.classifier = nn.Linear(48, 1)

    def embed(self, features):
        local = self.input(features).relu()
        neighbors = self.adjacency @ local
        return self.message(torch.cat([local, neighbors], dim=-1)).relu()

    def forward(self, features):
        nodes = self.embed(features)
        pooled = torch.cat([nodes.mean(dim=-2), nodes.amax(dim=-2)], dim=-1)
        return self.classifier(pooled).squeeze(-1)


def pretrain_guardian(model, features, steps, seed):
    """Mask tensor nodes and reconstruct their descriptors without labels."""
    generator = torch.Generator().manual_seed(seed)
    decoder = nn.Linear(24, features.shape[-1])
    optimizer = torch.optim.Adam([*model.parameters(), *decoder.parameters()], lr=0.01)
    for _ in range(steps):
        mask = torch.rand(features.shape[:-1], generator=generator) < 0.25
        if not mask.any():
            continue
        visible = features.masked_fill(mask.unsqueeze(-1), 0)
        predicted = decoder(model.embed(visible))
        loss = nn.functional.mse_loss(predicted[mask], features[mask])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
