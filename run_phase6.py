
"""Exercise authenticated rollback and compare client update aggregation."""
import argparse
from copy import deepcopy
import io
from pathlib import Path
import secrets

import torch

from neuralguard.gnn import EGraphSAGE
from neuralguard.graph_data import make_graph_dataset
from neuralguard.recovery import atomic_write, recover, seal
from neuralguard.reporting import save_results
from neuralguard.train_graph import evaluate_graph, train_graph
from neuralguard.weightspace import apply_task_vector, task_vector


def serialize(weights):
    buffer = io.BytesIO()
    torch.save(weights, buffer)
    return buffer.getvalue()


def run(quick=False):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    train, test, classes = make_graph_dataset(n_train=15 if quick else 35)
    epochs = 2 if quick else 12
    model = EGraphSAGE(train[0]["x"].shape[1], len(classes), hidden=32)
    base = train_graph(model, train[:5], len(classes), epochs=epochs)
    original = base.state_dict()
    payload = serialize(original)
    release = "neuralguard-recovery-demo-v1"
    key = secrets.token_bytes(32)
    tag = seal(payload, release, key)
    directory = Path("checkpoints/recovery_demo")
    backup, deployed = directory / "approved.pt", directory / "deployed.pt"
    atomic_write(backup, payload)
    atomic_write(deployed, payload)
    score = evaluate_graph(base, test, len(classes))["macro_f1"]

    # A truncated local demo file represents an interrupted checkpoint write.
    atomic_write(deployed, payload[:len(payload) // 2])
    recovered, restored = recover(deployed, backup, release, key, tag)
    assert restored and deployed.read_bytes() == payload
    restored_model = deepcopy(base)
    restored_model.load_state_dict(recovered)
    restored_score = evaluate_graph(restored_model, test, len(classes))["macro_f1"]
    assert score == restored_score
    print(f"Rollback restored macro-F1 {restored_score:.3f}")
    rows = [dict(experiment="Rollback", restored=restored, macro_f1=restored_score)]

    clients = []
    for index in range(5):
        partition = train[5 + index::5]
        client = train_graph(deepcopy(base), partition, len(classes), epochs=epochs, seed=index)
        clients.append(task_vector(original, client.state_dict()))
    for scenario in ("Clean clients", "One misconfigured client"):
        for method in ("Mean", "Coordinate median"):
            delta = {}
            for name in original:
                updates = [client[name] for client in clients]
                if scenario == "One misconfigured client":
                    updates[-1] = updates[-1] * 12
                stack = torch.stack(updates)
                delta[name] = stack.mean(0) if method == "Mean" else stack.median(0).values
            candidate = deepcopy(base)
            candidate.load_state_dict(apply_task_vector(original, delta, 1.0))
            result = evaluate_graph(candidate, test, len(classes))
            rows.append(dict(experiment="Federated update simulation", scenario=scenario,
                             method=method, **result))
            print(f"{scenario:25} {method:20} macro-F1 {result['macro_f1']:.3f}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    save_results("phase6", run(args.quick), args.quick)
