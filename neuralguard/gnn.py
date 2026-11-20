"""
Phase 1 models: three detectors that classify every EDGE (connection).

  1. FlowMLP        - looks at ONE connection only (like Phase 0)
  2. FlowMLP+stats  - one connection + hand-made counts about both computers
                      (how many connections, how many different partners).
                      This is the "fair" baseline: can simple counting beat a GNN?
  3. EGraphSAGE     - a Graph Neural Network. Each computer collects messages
                      from its neighbours (2 rounds = it "sees" 2 hops away),
                      then each connection is classified using both endpoints.

Written in plain PyTorch (no PyTorch Geometric) so every step is visible.
Based on the idea of E-GraphSAGE (Lo et al., 2022), with separate
"incoming" and "outgoing" messages, because direction matters in attacks:
a scanner SENDS to many machines, a DoS victim RECEIVES from many.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def scatter_mean(values, index, n):
    """Average all rows of `values` that share the same `index` (per node)."""
    out = values.new_zeros(n, values.size(1)).index_add_(0, index, values)
    count = values.new_zeros(n).index_add_(0, index, torch.ones_like(index, dtype=values.dtype))
    return out / count.clamp(min=1).unsqueeze(1)


def degree_features(src, dst, n):
    """Per node: log(#outgoing), log(#incoming), log(#distinct partners out/in)."""
    ones = torch.ones_like(src, dtype=torch.float32)
    out_deg = torch.zeros(n).index_add_(0, src, ones)
    in_deg = torch.zeros(n).index_add_(0, dst, ones)
    pairs = torch.unique(src * n + dst)
    ps, pd = pairs // n, pairs % n
    uniq_out = torch.zeros(n).index_add_(0, ps, torch.ones(len(ps)))
    uniq_in = torch.zeros(n).index_add_(0, pd, torch.ones(len(pd)))
    return torch.log1p(torch.stack([out_deg, in_deg, uniq_out, uniq_in], 1))


class FlowMLP(nn.Module):
    def __init__(self, d_edge, n_classes, hidden=64, use_host_stats=False):
        super().__init__()
        self.use_host_stats = use_host_stats
        d_in = d_edge + (8 if use_host_stats else 0)
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_classes))

    def forward(self, g):
        z = g["x"]
        if self.use_host_stats:
            deg = degree_features(g["src"], g["dst"], g["n_nodes"])
            z = torch.cat([z, deg[g["src"]], deg[g["dst"]]], 1)
        return self.net(z)


class EGraphSAGELayer(nn.Module):
    def __init__(self, d_node, d_edge, d_out):
        super().__init__()
        self.self_lin = nn.Linear(d_node, d_out)
        self.in_lin = nn.Linear(d_node + d_edge, d_out)   # messages arriving
        self.out_lin = nn.Linear(d_node + d_edge, d_out)  # messages leaving

    def forward(self, h, src, dst, e):
        n = h.size(0)
        msg_to_dst = self.in_lin(torch.cat([h[src], e], 1))   # "who talks to me"
        msg_to_src = self.out_lin(torch.cat([h[dst], e], 1))  # "who I talk to"
        agg_in = scatter_mean(msg_to_dst, dst, n)
        agg_out = scatter_mean(msg_to_src, src, n)
        return F.relu(self.self_lin(h) + agg_in + agg_out)


class EGraphSAGE(nn.Module):
    def __init__(self, d_edge, n_classes, hidden=64, n_layers=2):
        super().__init__()
        dims = [4] + [hidden] * n_layers  # nodes start with their 4 degree features
        self.layers = nn.ModuleList(
            EGraphSAGELayer(dims[i], d_edge, dims[i + 1]) for i in range(n_layers))
        self.head = nn.Sequential(nn.Linear(2 * hidden + d_edge, hidden), nn.ReLU(),
                                  nn.Linear(hidden, n_classes))

    def embed(self, g):
        src, dst, e = g["src"], g["dst"], g["x"]
        h = degree_features(src, dst, g["n_nodes"])
        for layer in self.layers:
            h = layer(h, src, dst, e)
        # classify each connection from: source node + destination node + its own features
        return torch.cat([h[src], h[dst], e], 1)

    def forward(self, g):
        return self.head(self.embed(g))
