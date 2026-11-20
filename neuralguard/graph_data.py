"""
Phase 1 data: turn network traffic into GRAPHS.

    computer (IP address)  -> node  (a dot)
    connection (flow)      -> edge  (a line from source to destination)

Real traffic is cut into TIME WINDOWS (e.g. every 5 minutes) and each window
becomes one graph. We train on some windows and test on later, unseen windows
(no data leakage between train and test).

Why graphs? A single port-scan packet looks harmless. But ONE computer
talking to 60 different computers in 5 minutes is obviously a scan. Only a
model that sees the whole map can notice that.

The synthetic attacks are "low and slow": half of the attack flows look
almost normal on their own (stealth=0.5). That is exactly the situation
where graph context should help. Results on synthetic data must still be
confirmed on real data (CIC-IDS2017 or the full UNSW-NB15 CSVs with IPs).
"""
import numpy as np
import torch

from .data import SYNTH_CLASSES, sample_flows

N_INTERNAL, N_EXTERNAL, N_SERVERS = 60, 40, 8


def _make_window(rng, stealth):
    n_nodes = N_INTERNAL + N_EXTERNAL
    servers = rng.choice(N_INTERNAL, N_SERVERS, replace=False)
    external = np.arange(N_INTERNAL, n_nodes)
    src, dst, lab = [], [], []

    def add(s, d, label):
        keep = s != d
        src.append(s[keep]); dst.append(d[keep]); lab.append(np.full(keep.sum(), label))

    # Normal: clients use popular servers + some peer-to-peer traffic
    popularity = rng.dirichlet(np.full(N_SERVERS, 0.7))
    add(rng.integers(0, n_nodes, 400), servers[rng.choice(N_SERVERS, 400, p=popularity)], 0)
    add(rng.integers(0, N_INTERNAL, 60), rng.integers(0, N_INTERNAL, 60), 0)

    # DoS: a few external attackers flood ONE server
    if rng.random() < 0.6:
        m = rng.integers(40, 80)
        attackers = rng.choice(external, rng.integers(1, 4), replace=False)
        add(rng.choice(attackers, m), np.full(m, rng.choice(servers)), 1)

    # Brute force: 1-2 attackers hammer the login (SSH) server
    if rng.random() < 0.6:
        m = rng.integers(30, 60)
        attackers = rng.choice(external, rng.integers(1, 3), replace=False)
        add(rng.choice(attackers, m), np.full(m, servers[0]), 2)

    # Port scan: ONE scanner touches many different machines
    if rng.random() < 0.6:
        m = rng.integers(40, 80)
        scanner = rng.integers(0, n_nodes)
        add(np.full(m, scanner), rng.choice(n_nodes, m, replace=False), 3)

    src, dst, y = map(np.concatenate, (src, dst, lab))
    x = _features_by_class(y, rng, stealth)
    return {"src": src, "dst": dst, "x": x, "y": y, "n_nodes": n_nodes}


def _features_by_class(y, rng, stealth):
    x = np.zeros((len(y), 10))
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        x[idx] = sample_flows(SYNTH_CLASSES[c], len(idx), rng, stealth)
    return x


def make_graph_dataset(seed=0, n_train=40, n_test=15, stealth=0.5):
    """Returns (train_windows, test_windows, class_names).

    Each window is a dict of torch tensors: src, dst, x (edge features), y, n_nodes.
    Feature scaling is fitted on TRAIN windows only.
    """
    rng = np.random.default_rng(seed)
    train = [_make_window(rng, stealth) for _ in range(n_train)]
    test = [_make_window(rng, stealth) for _ in range(n_test)]

    all_x = np.vstack([w["x"] for w in train])
    mu, sd = all_x.mean(0), all_x.std(0) + 1e-8

    def to_torch(w):
        return {
            "src": torch.as_tensor(w["src"], dtype=torch.long),
            "dst": torch.as_tensor(w["dst"], dtype=torch.long),
            "x": torch.as_tensor((w["x"] - mu) / sd, dtype=torch.float32),
            "y": torch.as_tensor(w["y"], dtype=torch.long),
            "n_nodes": w["n_nodes"],
        }
    return [to_torch(w) for w in train], [to_torch(w) for w in test], SYNTH_CLASSES


def keep_classes(window, classes):
    """Remove edges of other classes (simulates 'this attack did not exist yet')."""
    m = torch.isin(window["y"], torch.tensor(classes))
    return {k: (v[m] if torch.is_tensor(v) else v) for k, v in window.items()}
