
"""Masked-feature reconstruction and training with a fixed label budget."""
import torch
from torch import nn


def pretrain(model, windows, epochs, seed):
    """Reconstruct randomly hidden flow features using graph context."""
    generator = torch.Generator().manual_seed(seed)
    width = model.head[0].in_features
    features = windows[0]["x"].shape[1]
    decoder = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, features))
    optimizer = torch.optim.Adam([*model.layers.parameters(), *decoder.parameters()], lr=0.003)
    losses = []
    model.train()
    for _ in range(epochs):
        total, updates = 0.0, 0
        for index in torch.randperm(len(windows), generator=generator).tolist():
            graph = windows[index]
            inputs = graph["x"]
            hidden = torch.rand(len(inputs), generator=generator) < 0.3
            if not hidden.any():
                continue
            masked = inputs.masked_fill(hidden[:, None], 0.0)
            prediction = decoder(model.embed({**graph, "x": masked})[hidden])
            loss = nn.functional.mse_loss(prediction, inputs[hidden])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            updates += 1
        losses.append(total / max(updates, 1))
    return losses


def select_labels(windows, fraction, seed):
    """Give both methods exactly the same stratified set of labels."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.cat([window["y"] for window in windows])
    selected = torch.zeros_like(labels, dtype=torch.bool)
    for label in labels.unique():
        indices = (labels == label).nonzero().flatten()
        count = max(1, round(len(indices) * fraction))
        chosen = torch.randperm(len(indices), generator=generator)[:count]
        selected[indices[chosen]] = True
    return selected.split([len(window["y"]) for window in windows])


def train_labeled(model, windows, masks, classes, epochs, seed):
    generator = torch.Generator().manual_seed(seed)
    counts = torch.cat([window["y"][mask] for window, mask in zip(windows, masks)])
    weights = torch.bincount(counts, minlength=classes).clamp_min(1).float().reciprocal()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    model.train()
    for _ in range(epochs):
        for index in torch.randperm(len(windows), generator=generator).tolist():
            mask = masks[index]
            if not mask.any():
                continue
            graph = windows[index]
            loss = nn.functional.cross_entropy(model(graph)[mask], graph["y"][mask], weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model
