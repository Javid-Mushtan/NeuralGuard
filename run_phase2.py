
"""Compare graph detectors at equal label budgets with and without pretraining."""
import argparse
from copy import deepcopy

import torch

from neuralguard.gnn import EGraphSAGE
from neuralguard.graph_data import make_graph_dataset
from neuralguard.selfsup import pretrain, select_labels, train_labeled
from neuralguard.train_graph import evaluate_graph
from neuralguard.reporting import save_results


def run(quick=False):
    torch.set_num_threads(1)
    rows = []
    for seed in range(1 if quick else 3):
        train, test, classes = make_graph_dataset(seed=seed, n_train=12 if quick else 40)
        torch.manual_seed(seed)
        initial = EGraphSAGE(train[0]["x"].shape[1], len(classes), hidden=32)
        pretrained = deepcopy(initial)
        history = pretrain(pretrained, train, epochs=2 if quick else 15, seed=seed)
        for fraction in (0.01, 0.05, 0.10, 1.0):
            masks = select_labels(train, fraction, seed)
            for name, starting_model in (("Scratch", initial), ("Masked pretraining", pretrained)):
                model = train_labeled(deepcopy(starting_model), train, masks, len(classes),
                                      epochs=2 if quick else 20, seed=seed)
                score = evaluate_graph(model, test, len(classes))
                row = dict(seed=seed, fraction=fraction, method=name,
                           labels=sum(int(mask.sum()) for mask in masks),
                           reconstruction_loss=history[-1], **score)
                rows.append(row)
                print(f"{seed} {fraction:5.0%} {name:20} macro-F1 {score['macro_f1']:.3f}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    save_results("phase2", run(args.quick), args.quick)
