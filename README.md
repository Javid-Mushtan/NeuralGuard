# NeuralGuard - Phase 0

Weight-space programming for intrusion detection, plus model-integrity security.

## Run

```bash
pip install -r requirements.txt
python run_phase0.py
```

Outputs: `outputs/phase0_task_vector.png`, `outputs/phase0_results.json`, signed models in `checkpoints/`.

## Use the real dataset (UNSW-NB15)

Download `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` from the
official UNSW Canberra site and put them in `data/raw/`. The script switches to them
automatically. Without them it uses a synthetic demo dataset.

## What Phase 0 shows

| Step | Idea in simple words |
|---|---|
| Base model | Learns Normal, DoS and BruteForce traffic. Has never seen PortScan. |
| Fine-tuning | Learns PortScan but **forgets** DoS and BruteForce (catastrophic forgetting). |
| Task vector | `finetuned - base` = "the PortScan skill" as a list of numbers. |
| Task arithmetic | `base + alpha * skill`: picks the alpha that remembers old attacks AND learns the new one. |
| SHA-256 + HMAC | Every model file is fingerprinted and signed with a secret key. |
| Tamper test | Changing 1 weight barely moves accuracy, but the hash catches it. |
| Forged hash | Attacker also edits the stored hash, and the HMAC still catches it. |
| Weight anomaly | Pinpoints exactly which layer / how many weights were changed. |
| Rollback | Restores the trusted file from a backup (a preview of self-healing). |

## Phase 1: Graph Neural Network detector

```bash
python run_phase1.py      # about 2 minutes on CPU
```

Computers become **nodes** and connections become **edges**, with one graph per time window.
Train and test use different windows, so there is no leakage.
Three detectors classify every connection:

| Detector | Sees |
|---|---|
| FlowMLP | one connection only |
| FlowMLP + host stats | one connection + simple counts (how many partners each computer has) |
| GNN (E-GraphSAGE) | the connection + its whole 2-hop neighbourhood, with in/out direction |

Outputs: `outputs/phase1_gnn.png`, `outputs/phase1_results.json`.
The graph experiments use synthetic data only. Real graph data needs flow records
with IP addresses (CIC-IDS2017, or the full UNSW-NB15 CSVs, not the train/test partition files).

## Code map

```
neuralguard/data.py         dataset loading (UNSW-NB15 or synthetic) + flow sampler
neuralguard/model.py        MLP for Phase 0
neuralguard/graph_data.py   network -> graph windows (Phase 1)
neuralguard/gnn.py          FlowMLP, host-stats baseline, E-GraphSAGE (plain PyTorch)
neuralguard/train.py        training + macro-F1 evaluation
neuralguard/train_graph.py  training / evaluation over graph windows
neuralguard/weightspace.py  task vectors, weight arithmetic, layer change report
neuralguard/integrity.py    SHA-256, HMAC, signed model registry
run_phase0.py               Phase 0 experiment
run_phase1.py               Phase 1 experiment
```

`keys/hmac.key` is a secret. Never commit it.
