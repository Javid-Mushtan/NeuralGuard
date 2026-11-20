
"""Read labeled flow CSV files and split graph windows in time order."""
import numpy as np
import pandas as pd
import torch

from .data import SYNTH_CLASSES


def read_flow_windows(path, feature_names, window_minutes=5, train_fraction=0.75):
    if not feature_names or len(set(feature_names)) != len(feature_names):
        raise ValueError("Supply one or more distinct numeric feature columns")
    if window_minutes < 1 or not 0 < train_fraction < 1:
        raise ValueError("Use a positive window size and a training fraction between 0 and 1")
    required = ["timestamp", "src", "dst", "label"]
    if set(required).intersection(feature_names):
        raise ValueError("Features must exclude timestamp, endpoints, and labels")
    flows = pd.read_csv(path, dtype={"src": str, "dst": str})
    missing = set(required + feature_names).difference(flows.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
    if flows[required].isna().any().any():
        raise ValueError("Timestamps, endpoints, and labels must all be present")
    code = {name: index for index, name in enumerate(SYNTH_CLASSES)}
    labels = flows["label"].map(code)
    if labels.isna().any():
        raise ValueError(f"Expected one of these labels: {', '.join(SYNTH_CLASSES)}")
    flows["label"] = labels.astype("int64")
    flows["timestamp"] = pd.to_datetime(flows["timestamp"], utc=True, errors="raise")
    flows = flows.sort_values("timestamp")
    groups = [group for _, group in flows.groupby(flows["timestamp"].dt.floor(f"{window_minutes}min"))]
    split = int(len(groups) * train_fraction)
    if not 0 < split < len(groups):
        raise ValueError("The CSV must span enough time windows to split training and testing")

    def features(frame):
        matrix = frame[feature_names].to_numpy(dtype=np.float64)
        if not np.isfinite(matrix).all():
            raise ValueError("Flow features must be finite numeric values")
        return matrix

    training = features(pd.concat(groups[:split]))
    center = training.mean(axis=0)
    spread = training.std(axis=0)
    spread[spread == 0] = 1.0

    def convert(group):
        n_edges = len(group)
        nodes, addresses = pd.factorize(pd.concat([group["src"], group["dst"]], ignore_index=True))
        return {
            "src": torch.tensor(nodes[:n_edges], dtype=torch.long),
            "dst": torch.tensor(nodes[n_edges:], dtype=torch.long),
            "x": torch.tensor((features(group) - center) / spread, dtype=torch.float32),
            "y": torch.tensor(group["label"].to_numpy(), dtype=torch.long),
            "n_nodes": len(addresses),
        }

    return [convert(group) for group in groups[:split]], [convert(group) for group in groups[split:]]
