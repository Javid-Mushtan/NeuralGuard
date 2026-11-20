"""Training / evaluation over a list of graph windows (one graph per time window)."""
import random

import numpy as np
import torch
import torch.nn as nn

from .train import metrics


def train_graph(model, windows, n_classes, epochs=30, lr=3e-3, seed=0, *, reference=None, proximity=0.0):
    torch.manual_seed(seed)
    rnd = random.Random(seed)
    y_all = torch.cat([w["y"] for w in windows]).numpy()
    counts = np.bincount(y_all, minlength=n_classes).astype(np.float32)
    weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1), 0.0)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights / weights.max(), dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    order = list(range(len(windows)))
    model.train()
    for _ in range(epochs):
        rnd.shuffle(order)
        for i in order:
            opt.zero_grad()
            loss = loss_fn(model(windows[i]), windows[i]["y"])
            if reference is not None and proximity:
                penalty = sum((weight - reference[name]).square().sum()
                              for name, weight in model.named_parameters() if weight.requires_grad)
                loss = loss + proximity * penalty
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def evaluate_graph(model, windows, n_classes):
    model.eval()
    y = torch.cat([w["y"] for w in windows]).numpy()
    pred = torch.cat([model(w).argmax(1) for w in windows]).numpy()
    return metrics(y, pred, n_classes)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
