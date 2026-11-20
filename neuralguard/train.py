"""
Step 3: training and evaluation helpers.

We report macro-F1 instead of plain accuracy, because there is much more
normal traffic than attack traffic (accuracy would look good even if the
model ignored attacks).
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from .data import NEW_CLASS, OLD_CLASSES


def train(model, X, y, n_classes, epochs=20, lr=1e-3, batch_size=256, seed=0):
    torch.manual_seed(seed)
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))

    # Class weights: rare classes count more. Classes not in this data get 0.
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1), 0.0)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights / weights.max()))
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    return model


@torch.no_grad()
def evaluate(model, X, y, n_classes):
    model.eval()
    pred = model(torch.from_numpy(X)).argmax(1).numpy()
    return metrics(y, pred, n_classes)


def metrics(y, pred, n_classes):
    per_class = f1_score(y, pred, labels=list(range(n_classes)),
                         average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(per_class.mean()),
        "per_class_f1": [float(v) for v in per_class],
        "old_f1": float(per_class[OLD_CLASSES].mean()),  # remembers old attacks?
        "new_f1": float(per_class[NEW_CLASS]),           # learned the new attack?
    }
