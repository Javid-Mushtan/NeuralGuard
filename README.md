
# NeuralGuard

NeuralGuard is a research prototype for adapting network intrusion detectors in weight space and verifying model updates. It runs on CPU and includes a local dashboard for viewing experiment reports.

![Summary of NeuralGuard results on synthetic traffic](docs/results_summary.png)

New to the project? Read [How NeuralGuard works](COMPONENT_GUIDE.md) for a walkthrough from a single flow through the final dashboard.

## Run the project

Open a terminal in the folder containing this README.

```powershell
python -m pip install -r requirements.txt
python run_phase0.py
python run_phase1.py
python run_phase2.py
python run_phase3.py
python run_phase4_5.py
python run_phase6.py
python -m uvicorn dashboard:app
```

Open `http://127.0.0.1:8000` in your browser. The dashboard has a "How it works" overview, one interactive page per phase and a live Integrity Lab that tampers with a sandbox copy of `checkpoints/merged.pt` (your real checkpoints are never changed). Charts load Chart.js from a CDN, so they need an internet connection. The previous table-only page is kept as `dashboard_tables.html`. Interactive API documentation is at `/docs`. Run the Python scripts in the terminal to regenerate reports. Phases 2–6 accept `--quick` for smaller verification runs, which produce separate reports.

| Script | Experiment |
| --- | --- |
| `run_phase0.py` | Flow MLP, task-vector interpolation, checkpoint authentication, and rollback demonstration |
| `run_phase1.py` | Flow-only, host-statistics, and message-passing GNN baselines |
| `run_phase2.py` | Masked flow-feature reconstruction followed by training with 1%, 5%, 10%, or 100% of labels |
| `run_phase3.py` | Full fine-tuning, hard and soft sharing, LoRA, task arithmetic, and TIES-style merging. The merge strength is selected on validation windows. |
| `run_phase4_5.py` | Checkpoint zoo and weight-graph classification, with held-out model families and one held-out fault type |
| `run_phase6.py` | Authenticated checkpoint restoration and a five-client aggregation simulation |

## Evaluate your own flow data

Pass a timestamped CSV with `timestamp,src,dst,label` plus numeric features. Use ISO 8601 timestamps, consistently anonymized endpoints where appropriate, and labels `Normal`, `DoS`, `BruteForce`, or `PortScan`. Keep label-derived columns out of the feature list.

```powershell
python run_flow_benchmark.py data/raw/flows.csv --features duration bytes packets
```

The CSV benchmark groups records into five-minute windows by default and tests on the latest 25% of windows. It fits feature scaling on training windows and publishes its own report. Phase 0 separately supports the standard UNSW-NB15 partition CSVs through its existing data loader.

## Container

Build the image and run the dashboard with a read-only mount of locally generated reports.

```powershell
docker build -t neuralguard .
docker run --rm -p 127.0.0.1:8000:8000 --mount "type=bind,source=$($PWD.Path)/outputs,target=/app/outputs,readonly" neuralguard
```

Keep checkpoints and authentication keys local. The app only serves reports and the two baseline plots.

## Interpreting the results

The bundled experiments use synthetic traffic and simulated checkpoint faults. The Guardian's AUROC measures how well scores rank those faults, and the reported alert rates use a threshold estimated from clean training updates. A statistical alert warrants review. An authentication failure means the checkpoint differs from the approved bytes. Recovery requires an independently trusted release tag, key, and backup. The recovery demo generates those locally for each run.

Phases 0 and 1 sweep merge strengths on the same holdout they report and are exploratory. Phase 3 uses separate validation and test windows. Compare the reported old-class and new-class F1 together because improving one can hurt the other. Production data ingestion, deployment hardening, hypernetwork and alignment research, and a live federated service are outside this prototype.
