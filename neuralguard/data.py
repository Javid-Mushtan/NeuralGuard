"""
Step 1 of the pipeline: get network-traffic data.

Two possible sources:
  1. REAL data  -> UNSW-NB15 CSV files, if you put them in data/raw/
       UNSW_NB15_training-set.csv
       UNSW_NB15_testing-set.csv
  2. DEMO data  -> a synthetic network-flow generator (used automatically
                   when the real files are missing, so the project runs today).

In both cases we use 4 classes. The LAST class (index 3) is the
"new attack" that the base model will NOT see during its first training.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SYNTH_CLASSES = ["Normal", "DoS", "BruteForce", "PortScan"]
UNSW_CLASSES = ["Normal", "DoS", "Exploits", "Reconnaissance"]

OLD_CLASSES = [0, 1, 2]  # what the base model learns first
NEW_CLASS = 3            # the "new attack" we add later

SYNTH_FEATURES = [
    "log_duration", "log_src_bytes", "log_dst_bytes", "log_src_pkts",
    "log_dst_pkts", "log_conn_rate", "log_unique_dst_ports",
    "log_failed_logins", "syn_ratio", "log_mean_pkt_size",
]

# Average "fingerprint" of each traffic type (features are in log-space).
#                 dur  sbyt dbyt spk  dpk  rate port fail syn  pktsz
_CLASS_MEANS = {
    "Normal":     [1.0, 7.0, 8.0, 3.0, 3.0, 0.5, 0.5, 0.1, 0.20, 6.0],
    "DoS":        [0.2, 6.0, 2.0, 5.0, 0.5, 4.0, 0.7, 0.1, 0.80, 4.5],
    "BruteForce": [0.6, 5.5, 5.0, 2.5, 2.5, 2.5, 0.3, 2.5, 0.40, 5.0],
    "PortScan":   [0.1, 4.0, 2.5, 1.0, 0.7, 2.8, 3.5, 0.1, 0.85, 4.0],
}
_CLASS_SIZES = {"Normal": 6000, "DoS": 2000, "BruteForce": 2000, "PortScan": 2000}


def sample_flows(name: str, n: int, rng, stealth: float = 0.25):
    """Sample n flow-feature rows for one traffic type.

    A fraction `stealth` of attack flows is 'stealthy': pulled 60% of the
    way towards normal traffic, so single flows are hard to classify.
    """
    normal_mean = np.array(_CLASS_MEANS["Normal"])
    mean = np.tile(np.array(_CLASS_MEANS[name]), (n, 1))
    if name != "Normal":
        stealthy = rng.random(n) < stealth
        mean[stealthy] = 0.4 * mean[stealthy] + 0.6 * normal_mean
    x = mean + rng.normal(0, 0.9, size=mean.shape)
    x[:, 8] = np.clip(mean[:, 8] + rng.normal(0, 0.15, n), 0, 1)  # syn_ratio
    return x


def _synthetic(seed: int):
    """Generate realistic-looking (but fake) network flows (no graph)."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for label, name in enumerate(SYNTH_CLASSES):
        n = _CLASS_SIZES[name]
        xs.append(sample_flows(name, n, rng))
        ys.append(np.full(n, label))
    return np.vstack(xs), np.concatenate(ys), SYNTH_FEATURES, SYNTH_CLASSES


def _unsw(raw_dir: Path):
    """Load the real UNSW-NB15 dataset and keep only our 4 classes."""
    df = pd.concat([
        pd.read_csv(raw_dir / "UNSW_NB15_training-set.csv"),
        pd.read_csv(raw_dir / "UNSW_NB15_testing-set.csv"),
    ])
    df["attack_cat"] = df["attack_cat"].astype(str).str.strip()
    df = df[df["attack_cat"].isin(UNSW_CLASSES)]
    y = df["attack_cat"].map({n: i for i, n in enumerate(UNSW_CLASSES)}).to_numpy()
    X = df.drop(columns=["id", "attack_cat", "label"], errors="ignore")
    X = pd.get_dummies(X, columns=["proto", "service", "state"], dtype=float)
    # Traffic numbers are very skewed (a few huge flows), so compress them.
    X = np.sign(X) * np.log1p(np.abs(X))
    return X.to_numpy(dtype=float), y, list(X.columns), UNSW_CLASSES


def load_data(raw_dir="data/raw", seed: int = 0):
    raw_dir = Path(raw_dir)
    if (raw_dir / "UNSW_NB15_training-set.csv").exists():
        X, y, features, classes = _unsw(raw_dir)
        source = "UNSW-NB15 (real)"
    else:
        X, y, features, classes = _synthetic(seed)
        source = "synthetic demo data (put UNSW-NB15 CSVs in data/raw/ to use real data)"

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed)
    scaler = StandardScaler().fit(X_tr)  # fit on TRAIN only (no leakage)
    return {
        "X_train": scaler.transform(X_tr).astype(np.float32),
        "X_test": scaler.transform(X_te).astype(np.float32),
        "y_train": y_tr.astype(np.int64),
        "y_test": y_te.astype(np.int64),
        "features": features,
        "classes": classes,
        "source": source,
    }
