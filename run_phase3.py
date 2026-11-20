
"""Compare weight-space adaptation methods with a separate validation split."""
import argparse
from copy import deepcopy

import torch

from neuralguard.adaptation import add_adapters, fold_adapters, merge_ties
from neuralguard.gnn import EGraphSAGE
from neuralguard.graph_data import keep_classes, make_graph_dataset
from neuralguard.reporting import save_results
from neuralguard.train_graph import evaluate_graph, train_graph
from neuralguard.weightspace import apply_task_vector, task_vector


def run(quick=False):
    torch.set_num_threads(1)
    rows = []
    for seed in range(1 if quick else 3):
        windows, test, labels = make_graph_dataset(seed=seed, n_train=18 if quick else 48)
        train, validation = windows[:-6], windows[-6:]
        n_classes = len(labels)
        old_graphs = [keep_classes(g, [0, 1, 2]) for g in train]
        update_graphs = [keep_classes(g, [0, 3]) for g in train]
        # Recenter on old training flows so held-out examples do not fit preprocessing.
        old_features = torch.cat([g["x"] for g in old_graphs])
        mean, std = old_features.mean(0), old_features.std(0).clamp_min(1e-6)

        def normalize(graphs):
            return [{**g, "x": (g["x"] - mean) / std} for g in graphs]

        old_graphs, update_graphs, validation, test = map(
            normalize, (old_graphs, update_graphs, validation, test))
        torch.manual_seed(seed)
        model = EGraphSAGE(old_features.shape[1], n_classes, hidden=32)
        epochs = 2 if quick else 20
        base = train_graph(model, old_graphs, n_classes, epochs=epochs, seed=seed)
        fine = train_graph(deepcopy(base), update_graphs, n_classes, epochs=epochs, seed=seed)
        adapter = train_graph(add_adapters(base), update_graphs, n_classes, epochs=epochs, seed=seed)
        folded = fold_adapters(adapter, base)
        # Hard sharing preserves a common encoder and fits a task-specific head.
        shared = deepcopy(base).requires_grad_(False)
        shared.layers = base.layers.requires_grad_(False)
        shared.head.requires_grad_(True)
        shared = train_graph(shared, update_graphs, n_classes, epochs=epochs, seed=seed)
        # Soft sharing keeps a separate copy and penalizes drift from the old model.
        soft = train_graph(deepcopy(base).requires_grad_(True), update_graphs, n_classes, epochs=epochs, seed=seed,
                           reference=base.state_dict(), proximity=0.05)
        with torch.no_grad():
            torch.testing.assert_close(adapter(validation[0]), folded(validation[0]), atol=1e-5, rtol=1e-5)

        base_weights = base.state_dict()
        deltas = []
        for subset in (update_graphs[::2], update_graphs[1::2]):
            specialist = train_graph(deepcopy(base).requires_grad_(True), subset, n_classes, epochs=epochs, seed=seed)
            deltas.append(task_vector(base_weights, specialist.state_dict()))
        total = sum(p.numel() for p in base.parameters())
        adapter_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
        trials = [("Base", base, 0, None), ("Fine-tuning", fine, total, None),
                  ("Low-rank adapters", folded, adapter_params, None),
                  ("Hard sharing", shared, sum(p.numel() for p in shared.head.parameters()), None),
                  ("Soft sharing", soft, total, None)]
        for name, delta in (("Task arithmetic", task_vector(base_weights, fine.state_dict())),
                            ("TIES merging", merge_ties(deltas))):
            candidates = []
            for alpha in (0.25, 0.5, 0.75, 1.0, 1.25):
                candidate = deepcopy(base)
                candidate.load_state_dict(apply_task_vector(base_weights, delta, alpha))
                result = evaluate_graph(candidate, validation, n_classes)
                old, new = result["old_f1"], result["new_f1"]
                candidates.append((2 * old * new / max(old + new, 1e-9), alpha, candidate))
            _, alpha, selected = max(candidates, key=lambda trial: trial[0])
            trials.append((name, selected, total, alpha))
        for name, candidate, params, alpha in trials:
            result = evaluate_graph(candidate, test, n_classes)
            rows.append(dict(seed=seed, method=name, trainable_parameters=params, alpha=alpha, **result))
            print(f"{seed} {name:20} old={result['old_f1']:.3f} new={result['new_f1']:.3f}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    save_results("phase3", run(args.quick), args.quick)
