"""
Step 2: the neural network (a simple MLP for Phase 0).

  input features -> [body: Linear -> ReLU -> Linear -> ReLU] -> [head: Linear] -> 4 scores

The "body" learns general traffic patterns.
The "head" turns those patterns into a class (Normal / DoS / ...).
In Phase 1 this MLP gets replaced by a Graph Neural Network.
"""
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, n_inputs: int, n_classes: int, hidden=(64, 32)):
        super().__init__()
        layers, d = [], n_inputs
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        return self.head(self.body(x))
