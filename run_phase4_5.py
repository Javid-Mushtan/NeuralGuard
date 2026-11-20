
"""Build a grouped checkpoint zoo and evaluate weight-only anomaly warnings."""
import argparse
from copy import deepcopy

import torch
from sklearn.metrics import roc_auc_score

from neuralguard.gnn import EGraphSAGE
from neuralguard.graph_data import make_graph_dataset
from neuralguard.guardian import WeightGuardian, describe_update, parameter_adjacency, pretrain_guardian
from neuralguard.reporting import save_results
from neuralguard.train_graph import train_graph
from neuralguard.weightspace import task_vector


def build_zoo(quick):
    records = []
    families = 6 if quick else 24
    for family in range(families):
        train, _, classes = make_graph_dataset(seed=family, n_train=6 if quick else 14)
        torch.manual_seed(family)
        base = EGraphSAGE(train[0]["x"].shape[1], len(classes), hidden=16)
        train_graph(base, train, len(classes), epochs=1 if quick else 4, seed=family)
        origin = base.state_dict()
        generator = torch.Generator().manual_seed(family + 1000)
        for partition in (train[::2], train[1::2]):
            clean = train_graph(deepcopy(base), partition, len(classes),
                                epochs=2 if quick else 5, seed=family).state_dict()
            delta = task_vector(origin, clean)
            records.append((family, "clean", describe_update(origin, clean)))
            multiplier = 1.25 + 0.75 * torch.rand((), generator=generator).item()
            scaled = {name: tensor + multiplier * delta[name] for name, tensor in origin.items()}
            records.append((family, "overscaled", describe_update(origin, scaled)))
            faulty = {name: tensor.clone() for name, tensor in clean.items()}
            names = [name for name in faulty if name.endswith(".weight")]
            name = names[int(torch.randint(len(names), (), generator=generator))]
            faulty[name].add_(torch.randn(faulty[name].shape, generator=generator) * 0.02)
            records.append((family, "tensor_noise", describe_update(origin, faulty)))
    return records, parameter_adjacency(origin)


def run(quick=False):
    torch.set_num_threads(1)
    records, adjacency = build_zoo(quick)
    families = max(row[0] for row in records) + 1
    split = families * 2 // 3
    training = [row for row in records if row[0] < split and row[1] != "tensor_noise"]
    testing = [row for row in records if row[0] >= split]
    train_x = torch.stack([row[2] for row in training])
    train_y = torch.tensor([row[1] != "clean" for row in training]).float()
    test_x = torch.stack([row[2] for row in testing])
    center = train_x.mean(dim=(0, 1))
    scale = train_x.std(dim=(0, 1)).clamp_min(1e-4)
    train_x, test_x = (train_x - center) / scale, (test_x - center) / scale
    scores = {"Weight magnitude": (train_x[:, :, 2].mean(dim=-1), test_x[:, :, 2].mean(dim=-1))}
    for use_pretraining in (False, True):
        torch.manual_seed(42)
        model = WeightGuardian(adjacency)
        if use_pretraining:
            pretrain_guardian(model, train_x[train_y == 0], 10 if quick else 80, seed=42)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
        for _ in range(20 if quick else 100):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(train_x), train_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            scores["Pretrained weight GNN" if use_pretraining else "Weight GNN"] = (model(train_x), model(test_x))
    rows = []
    for method, (training_scores, predictions) in scores.items():
        threshold = torch.quantile(training_scores[train_y == 0], 0.95)
        alerts = predictions > threshold
        clean = [i for i, row in enumerate(testing) if row[1] == "clean"]
        false_positive_rate = alerts[clean].float().mean().item()
        for scenario in ("overscaled", "tensor_noise"):
            selected = [i for i, row in enumerate(testing) if row[1] in ("clean", scenario)]
            truth = [testing[i][1] == scenario for i in selected]
            auc = float(roc_auc_score(truth, predictions[selected].numpy()))
            faulty = [i for i, row in enumerate(testing) if row[1] == scenario]
            rows.append(dict(method=method, scenario=scenario, roc_auc=auc,
                             false_positive_rate=false_positive_rate,
                             recall=alerts[faulty].float().mean().item(),
                             training_families=split, test_families=families - split,
                             zoo_size=len(records), seen_during_training=scenario == "overscaled"))
            print(f"{method:24} {scenario:15} AUROC {auc:.3f}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    save_results("phase4_5", run(args.quick), args.quick)
