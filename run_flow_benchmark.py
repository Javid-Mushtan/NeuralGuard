
"""Compare flow-only and graph models on a timestamped CSV."""
import argparse

import torch

from neuralguard.data import SYNTH_CLASSES
from neuralguard.flow_csv import read_flow_windows
from neuralguard.gnn import EGraphSAGE, FlowMLP
from neuralguard.reporting import save_results
from neuralguard.train_graph import count_params, evaluate_graph, train_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--features", nargs="+", required=True)
    parser.add_argument("--window-minutes", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    train, test = read_flow_windows(args.csv, args.features, args.window_minutes)
    width, classes = len(args.features), len(SYNTH_CLASSES)
    rows = []
    for name, model in (
        ("Flow features", FlowMLP(width, classes)),
        ("Flow and host statistics", FlowMLP(width, classes, use_host_stats=True)),
        ("Graph detector", EGraphSAGE(width, classes)),
    ):
        train_graph(model, train, classes, epochs=args.epochs)
        result = evaluate_graph(model, test, classes)
        rows.append(dict(method=name, training_windows=len(train), test_windows=len(test),
                         parameters=count_params(model), **result))
        print(f"{name:27} macro-F1 {result['macro_f1']:.3f}")
    save_results("flow_benchmark", rows)


if __name__ == "__main__":
    main()
