# How NeuralGuard works

Start with one question. A computer has just connected to a server. Given the measurements for that connection and the activity around it, which kind of traffic does the detector predict? Now imagine updating that detector. Can it learn a new class while remembering the earlier ones? Can we tell whether the saved update is the version we approved? These questions explain why the project has a traffic model, weight-editing tools, and integrity checks.

## Start here on your computer

Open the **inner NeuralGuard folder** that contains `run_phase0.py`, `dashboard.py`, and `requirements.txt`. Commands below use PowerShell in that folder. With Python available, run:

```powershell
cd D:\Desktop\NeuralGuard\NeuralGuard
python -m pip install -r requirements.txt
python run_phase0.py
```

The terminal should identify the data source, print scores for the original and updated detectors, check the saved models, and end with `Phase 0 complete.` Open `outputs/phase0_task_vector.png`. Follow the two curves as the update strength increases. Where does the new class begin to improve? Where do the old classes start to suffer?

The numbered phases are experiments you can run individually. For example, Phase 3 trains its own base detector. It can run even if Phase 2 has never run. The scripts share Python modules. The dashboard reads the reports those scripts save. Rerunning an experiment refreshes its named report.

| If you want to… | Start with |
| --- | --- |
| Understand how one connection becomes a prediction | [Phase 0 runner](run_phase0.py), then [the model](neuralguard/model.py) |
| Understand how neighboring connections help | [Phase 1 runner](run_phase1.py), then [the graph detector](neuralguard/gnn.py) |
| See how training works with few labels | [Phase 2 runner](run_phase2.py) |
| See exactly where model weights are edited | [Phase 3 runner](run_phase3.py), then [adaptation methods](neuralguard/adaptation.py) |
| Understand how one AI can inspect another | [Combined Phase 4 and 5 runner](run_phase4_5.py) |
| Understand how a damaged file is restored | [Phase 6 runner](run_phase6.py) |
| Explore saved results | [Dashboard server](dashboard.py) and [browser interface](dashboard.html) |

## The vocabulary, using one connection

Suppose `workstation-A` connects to `server-B`. A **flow** is a record summarizing communication, such as how long it lasted or how many bytes were sent. A **feature** is one measurement from the record. A **label** is the known category used to teach or evaluate the model. In the synthetic experiments the four categories, in score order, are Normal, DoS (denial of service), BruteForce (repeated login attempts), and PortScan (probing for services).

A **tensor** is an array of numbers. If you collect ten features for each of 32 flows, the input tensor has shape `[32, 10]`. The detector returns a tensor of shape `[32, 4]`, one score per class per flow. For illustrative scores `[0.2, -0.8, 2.4, 0.1]`, the largest value has index 2, so the predicted class is BruteForce. These raw scores are called *logits*.

A **weight** is a number inside the model that training adjusts. A **checkpoint** saves a particular version of the model's parameters. A **report** saves measurements about an experiment. Loading a report lets you inspect the scores. Reconstructing a detector requires its matching model definition, weights, input feature order, and preprocessing.

## Phase 0 — Learn from individual flows and edit the weights

### 1. Prepare the data

`load_data()` returns training inputs and labels, test inputs and labels, feature names, class names, and a data-source description. **Training** examples teach the weights. **Test** examples measure how well the learned weights work on other examples. [Data loader](neuralguard/data.py)

The default generator makes 6,000 Normal and 2,000 examples of each attack. Its ten columns describe duration, bytes in both directions, packets in both directions, connection rate, distinct destination ports, failed logins, SYN ratio, and mean packet size. It adds random variation so that class patterns overlap. The stratified split preserves class proportions, yielding 8,400 training and 3,600 test flows. The scaler learns a mean and spread from training rows and uses them to put both sets on the same scale.

Phase 0 also accepts `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` under `data/raw/`. Supply both. The loader combines the partitions, retains Normal, DoS, Exploits, and Reconnaissance, encodes categorical fields, compresses large values with a logarithm, then makes a new stratified 70/30 split. Interpret these results as a custom split. Here label 3 means **Reconnaissance**. In a synthetic run label 3 means **PortScan**.

### 2. Turn features into class scores

The multilayer perceptron (MLP) has a **body** and a **head**. The body turns the ten synthetic features into 64 intermediate values and then 32. Each linear layer uses a matrix of weights and a bias. A ReLU activation sets negative intermediate values to zero so the model can learn nonlinear patterns. The head maps the 32 values to four scores. [MLP definition](neuralguard/model.py)

During training, the model predicts a batch of flows. Weighted cross-entropy measures how far its scores are from the labels and gives rare classes more influence. PyTorch computes gradients, which describe how a small weight change would affect that loss. The Adam optimizer uses them to update the weights. One pass over the training examples is an **epoch**. Evaluation selects the largest score per flow and compares the predicted and known classes. [Training loop and metrics](neuralguard/train.py)

### 3. Compare three training situations

1. The **joint reference** sees all four classes during training. It gives a comparison score for a detector trained with all labels available.
2. The **base** detector trains on labels 0, 1, and 2. PortScan examples are held out of this training step. The head already has a fourth output so all model versions have compatible shapes.
3. A copy of the base detector **fine-tunes** on Normal and PortScan. It can get better at PortScan while getting worse at DoS or BruteForce. Measure that loss of earlier performance as *forgetting*.

### 4. Interpolate a model update

PyTorch's `state_dict()` maps names such as `head.weight` to parameter tensors. `task_vector()` subtracts matching tensors from two versions with the same starting model. `apply_task_vector()` scales each difference and adds it back. [Weight-space functions](neuralguard/weightspace.py)

```text
update = fine_tuned_weights - base_weights
candidate = base_weights + alpha * update
```

For a single weight that moved from 2.0 to 3.0, the update is +1.0. At alpha 0.6, the candidate weight is 2.6. The code repeats that arithmetic for every corresponding number, including biases. Alpha 0 gives the base, 1 gives the fine-tuned model, and values greater than 1 extend the update. Each candidate can be evaluated without another training run.

The script tries alpha 0 through 1.5. It scores candidates by the harmonic mean of old-class and new-class F1, which rewards candidates that do well on both. Phases 0 and 1 select alpha on the holdout they also report, so their best scores are exploratory. Phase 3 uses separate validation windows for the choice.

### 5. Verify the checkpoint

`ModelRegistry.register()` records the filename, SHA-256 digest, keyed HMAC, and metadata in `checkpoints/manifest.json`. The digest fingerprints the exact file bytes. The HMAC authenticates those bytes using `keys/hmac.key`. In this registry the tag covers the file contents. Trust in the name, path, and registration metadata also depends on protecting the manifest. [Integrity registry](neuralguard/integrity.py)

The local demonstration changes one weight and checks the resulting file. Its accuracy can stay almost the same while the fingerprint changes. A second check simulates an updated reference digest in memory and detects the keyed-tag mismatch. `layer_change_report()` counts changed values and measures their size per tensor. Finally, the script copies the backed-up checkpoint into place and verifies it again. A mismatch tells you verification failed. Establishing why the file changed takes additional evidence.

## Phase 1 — Use the network around each flow

A **graph window** groups connections together. Each computer is a node and each flow is a directed edge. Suppose A sends three flows to B and one to C. A has four outgoing connections and two distinct outgoing partners. B has three incoming connections from one partner in this example. Those counts give the detector context for interpreting a single A-to-B flow.

| Field in one graph | Contents |
| --- | --- |
| `src`, `dst` | Integer source and destination node IDs, one pair per edge |
| `x` | A row of numeric features per edge, with shape `[edge_count, feature_count]` |
| `y` | The known class ID for each edge |
| `n_nodes` | Number of nodes available in this window |

The synthetic generator makes separate training and test windows, with internal hosts, external hosts, and servers. Its *stealth* setting controls the fraction of synthetic attack edges whose average features are moved closer to normal. A real timestamped CSV takes a separate route described below. [Synthetic graph construction](neuralguard/graph_data.py)

The experiment compares three models on matching windows. **FlowMLP** sees the flow's own measurements. **FlowMLP with host statistics** also sees four counts at each endpoint. **EGraphSAGE** learns how to use nearby flows. Here is one prediction through its code:

1. `degree_features()` gives each host four starting values from incoming and outgoing counts and distinct partners. A logarithm compresses large counts.
2. In `EGraphSAGELayer`, each edge sends a learned message to each endpoint. Incoming and outgoing messages have separate weights. `scatter_mean()` averages messages arriving in each group.
3. Each host combines those averages with its own transformed features. Two layers let information travel across two graph steps.
4. `embed()` joins the source host vector, destination host vector, and edge features. `forward()` passes that vector through the head to obtain four scores **for that edge**.

`train_graph()` uses one window per training step. `evaluate_graph()` gathers predictions across test windows and calls the same scoring function used in Phase 0. The full comparison uses three seeds and four stealth settings. A **seed** controls random choices so a configuration can be repeated. The script also repeats the task-vector experiment for a GNN and registers its base and merged checkpoints. [Graph models](neuralguard/gnn.py) · [Graph training](neuralguard/train_graph.py)

**Try inspecting one graph.** Run this in the project terminal. The first shape shows the flows and features. The second has the same number of flows and four class scores. This uses an untrained detector to show the interface.

```powershell
python -c "from neuralguard.graph_data import make_graph_dataset; from neuralguard.gnn import EGraphSAGE; train, test, names = make_graph_dataset(); g = train[0]; print(g['x'].shape, EGraphSAGE(10, 4)(g).shape, names)"
```

## Phase 2 — Learn from flows with few labels

Imagine knowing who communicated and how many bytes each connection carried, but having human-reviewed labels for only 1% of the flows. The feature measurements themselves can provide a practice task.

1. `pretrain()` randomly selects roughly 30% of the edges in each training window. It zeros their feature rows while keeping their endpoints in the graph.
2. The graph encoder computes an embedding for each selected flow. A small temporary **decoder** predicts its original feature values. Mean squared error measures the reconstruction mistake. This step trains the encoder and decoder using the original measurements as targets.
3. `select_labels()` picks a reproducible share from each class. Both comparison models get exactly those same labeled edges. This sampling simulates label scarcity using known experiment labels.
4. `train_labeled()` gives the model the whole graph and computes classification loss on selected edges. One model starts from the initial random weights. The other starts with the pretrained encoder. Both use their classification heads for this stage.

The full report compares 1%, 5%, 10%, and 100% label budgets across three seeds. Compare `macro_f1` for the **same seed and fraction**. The `reconstruction_loss` value describes the pretraining run and is repeated on both rows. A smaller reconstruction error alone cannot tell you which detector classifies traffic better. [Phase 2 functions](neuralguard/selfsup.py)

## Phase 3 — Compare ways to update the same detector

Phase 3 builds one old-class GNN per seed. It uses old-class training flows for feature scaling, keeps six windows for validation, and evaluates the selected models on separate test windows. Full runs report three seeds. The following methods all start from the corresponding base. [Phase 3 experiment](run_phase3.py) · [Adapter and merge functions](neuralguard/adaptation.py)

| Method in the report | What happens to the weights |
| --- | --- |
| Base | Evaluate the original detector to measure its starting point. |
| Fine-tuning | Copy the detector and train all its parameters on Normal and PortScan. |
| Hard sharing | Reuse the frozen encoder layers in a second model and train its own classification head. |
| Soft sharing | Train a separate copy. Add a cost proportional to the squared distance of its parameters from the base, with coefficient 0.05. |
| Low-rank adapters | Freeze the original encoder matrices. Add two small matrices per encoder linear operation with inner dimension 4, and train those plus the last head layer. Fold their product into each original matrix for inference. The runner checks that folded and adapter scores agree on a validation graph. |
| Task arithmetic | Extract the full fine-tuning update, then select how much to add back. |
| TIES merging | Train two specialists on alternating subsets of update windows. Keep the largest half of each update by absolute size, choose a sign per position, and average entries that agree with it. Select a strength for the combined update. |

Read `old_f1` and `new_f1` side by side. For the two merge methods, `alpha` records the strength chosen by validation. `trainable_parameters` reports a parameter count for the adaptation method. TIES trains two specialists, so this count alone cannot measure its total compute cost.

## Phases 4 and 5 — Let a second GNN inspect model updates

**Phase 4 creates the examples.** One *family* consists of a base detector and updates derived from it. The runner trains a base on synthetic windows and makes two clean fine-tuned updates using different subsets. Each clean update also produces two simulated fault examples, one with an oversized update and one with noise in a single weight tensor. A full run has 24 families × 2 subsets × 3 conditions = **144 update records**. The zoo is assembled in memory. The JSON report stores evaluation summaries. [Zoo construction and evaluation](run_phase4_5.py)

**Phase 5 scores the examples.** In this graph, a node represents a whole named parameter tensor, such as a layer's bias vector. Edges join tensors in the same or neighboring model stages. For each node, `describe_update()` compares the candidate with its base. It records the signed mean, mean absolute size, root-mean-square size, largest absolute value, and median absolute value of the scaled changes, plus cosine similarity between the base and candidate tensors. Scaling accounts for the typical size of the base tensor.

`WeightGuardian` combines each node's measurements with the average from its neighbors, pools the resulting vectors across the graph using mean and maximum, and emits one anomaly score for the update. The runner compares a weight-magnitude baseline, a supervised Guardian, and a Guardian first pretrained to reconstruct hidden descriptors of clean updates. [Weight Guardian](neuralguard/guardian.py)

The full experiment trains on 16 families and tests on eight different families, keeping relatives together. Training uses clean and oversized updates. Tensor noise appears only during testing. The alert threshold is the 95th percentile of **clean training** scores. The observed false-positive rate on new families can differ from 5%. The labels in this experiment describe simulated faults. Interpreting an alert as evidence of deliberate poisoning would require a separate investigation.

## Phase 6 — Recover a model and combine client updates

**Recovery.** The runner serializes a detector, generates a per-run secret key, and computes an HMAC over its release name and exact bytes. It writes approved and deployed copies, then truncates the deployed demo file to model an interrupted write. `recover()` checks the deployed bytes against the expected tag. If verification fails, it authenticates the backup, loads the verified bytes with `weights_only=True`, and replaces the damaged file using an atomic rename. An invalid backup causes verification to fail before replacement. The experiment checks for byte equality and equal macro-F1 after restoration. [Recovery implementation](neuralguard/recovery.py)

**Federated simulation.** Five local client models start from one base and train on different groups of windows. Each contributes the difference between its new weights and the base. The runner compares two ways to combine those numbers, their mean and their median at each parameter position. For example, five changes of 1, 1, 2, 2, and 14 have mean 4 and median 2. The simulation evaluates clean clients and a scenario where one client scales its update by 12. These clients run in one Python process.

**How the security components relate.** Phase 5 answers “Does this update resemble the faulty examples?” Phase 6 recovery answers “Do these bytes match this approved release?” In the implemented recovery path, authentication failure triggers restoration. The Guardian score is reported separately. [Phase 6 runner](run_phase6.py)

## Phase 7 — Read results in the dashboard

From the project folder, start the local web server and open `http://127.0.0.1:8000`. Stop the server with Ctrl+C.

```powershell
python -m uvicorn dashboard:app
```

The browser loads `dashboard.html` and asks FastAPI which experiment reports exist. Selecting an experiment and a run fetches its JSON. JavaScript turns the rows into a table, offers a method filter for rows with a `method` field, and loads the saved plots for Phases 0 and 1. Training runs from the terminal. The dashboard can display completed results even after the training process exits. [Server routes](dashboard.py) · [Browser code](dashboard.html)

| Request | What comes back |
| --- | --- |
| `GET /` | The dashboard page |
| `GET /api/experiments` | Available experiment IDs and which full or quick reports exist |
| `GET /api/experiments/phase3/full` | The full adaptation results. Substitute another registered ID or available mode. |
| `GET /api/charts/phase1` | The saved Phase 1 plot. Phase 0 also has a plot. |
| `GET /docs` | FastAPI's interactive API reference |

## Run order and files to look for

Run each command from the project root. The last four runners in this table accept `--quick`, which saves a separate short-run report. Remove that flag to reproduce the full configuration.

| Command | First result to inspect under `outputs/` |
| --- | --- |
| `python run_phase0.py` | `phase0_task_vector.png` and `phase0_results.json` |
| `python run_phase1.py` | `phase1_gnn.png` and `phase1_results.json` |
| `python run_phase2.py --quick` | `phase2_quick_results.json` — compare equal label budgets |
| `python run_phase3.py --quick` | `phase3_quick_results.json` — compare old and new F1 |
| `python run_phase4_5.py --quick` | `phase4_5_quick_results.json` — inspect false alarms as well as AUROC |
| `python run_phase6.py --quick` | `phase6_quick_results.json` — find the rollback record and four aggregation comparisons |

`reporting.py` writes the newer experiments' lists of result rows to JSON. Phases 0 and 1 write their own richer JSON objects and plots. Model checkpoints and the manifest live under `checkpoints/`. Recovery demo copies live under `checkpoints/recovery_demo/`. The registry's persistent local HMAC key lives under `keys/`. The Phase 6 release key exists in memory for that run. Git excludes keys, checkpoints, raw data, and generated results. [Report writer](neuralguard/reporting.py) · [Git exclusions](.gitignore)

## Use timestamped flow data

The separate CSV benchmark accepts a header such as `timestamp,src,dst,label,duration,bytes,packets`. An example row is `2025-01-01T10:02:00Z,A,B,Normal,0.2,1200,8`. Supply multiple time windows and representative labeled examples. Use the four synthetic class names with their exact spelling. Give each endpoint a consistent identifier. Choose numeric, finite feature columns and keep labels and identifiers out of that list.

```powershell
python run_flow_benchmark.py data/raw/flows.csv --features duration bytes packets
```

The loader sorts timestamps, groups rows into five-minute windows by default, and uses the earliest 75% of occupied windows, rounded down, for training. It computes feature scaling from those training windows and maps endpoints to node IDs within each window. The runner trains all three Phase 1 detector types and writes `outputs/flow_benchmark_results.json`. Choose **Timestamped traffic CSV** in the dashboard to see it. The numbered graph experiments continue to use their own synthetic window generator. [CSV loader](neuralguard/flow_csv.py) · [Benchmark entry point](run_flow_benchmark.py)

## Read a result correctly

| Metric | Question it answers |
| --- | --- |
| Accuracy | What fraction of all flows got the correct label? Common classes have more influence. |
| Precision / recall for one class | Of the flows called that class, how many were correct? Of all true flows of that class, how many did the model find? |
| F1 / macro-F1 | F1 combines precision and recall using their harmonic mean. Macro-F1 averages the four individual F1 values equally. |
| Old F1 / new F1 | Old F1 averages the first three class scores, **including Normal**. New F1 is the fourth class score. |
| AUROC | How often does a randomly chosen faulty update receive a higher risk score than a clean update? A tie counts as half. |
| Guardian recall / false-positive rate | At the chosen threshold, what share of faults trigger an alert? What share of clean updates also trigger one? |

For a worked reading, the three-seed synthetic Phase 3 run reported mean old F1 **0.829** and new F1 **0.842** for task arithmetic. That supports a specific claim about this held-out class, generator, and split. It is possible to reproduce the calculation by filtering `phase3_results.json` to `method == "Task arithmetic"` and averaging each F1 column across the three rows. Confirming performance on an operational network requires measurements on representative traffic.

## Project plumbing and troubleshooting

- **Python package.** The top-level runners coordinate the experiments. The `neuralguard/` package contains reusable functions. Its `__init__.py` marks the package and lets statements such as `from neuralguard.gnn import EGraphSAGE` find the model. [Package entry](neuralguard/__init__.py)
- **Libraries.** PyTorch trains the networks and handles tensors. NumPy and pandas prepare the records. Scikit-learn handles splitting, scaling, and metrics. Matplotlib makes the baseline plots. Uvicorn serves the FastAPI app. [Dependencies](requirements.txt)
- **Container.** The Dockerfile installs CPU PyTorch and the dependencies, copies the application, and starts the web server as a non-root user on port 8000. The container setup expects a mount of the reports you generated. The README contains the PowerShell build and run commands. Local Python runs were verified. Container execution remains unverified. [Dockerfile](Dockerfile) · [Build exclusions](.dockerignore) · [Run instructions](README.md)
- **Python cannot find a package.** Run `python -m pip install -r requirements.txt` with the same Python interpreter you use for training. If it cannot find the script or requirements file, check that the terminal is in the inner project folder.
- **The dashboard says to run an experiment.** Check whether its JSON file exists under the project's `outputs/`. Run the matching script from the project root, then refresh the page. The quick and full modes use different filenames.
- **The CSV loader rejects a file.** Check required columns, label spelling, finite numeric features, and whether the timestamps span enough occupied windows to form both training and test sets.
- **An authentication check fails during the exercise.** Read the stage name in the terminal. A mismatch after the deliberate modification is expected. The later rollback stage should report successful verification. In a real release workflow the key, release tag, and approved backup require independent protection.

For a first code-reading session, open `run_phase0.py` beside `neuralguard/weightspace.py`. Follow `base.state_dict()` into `task_vector()`, then into `apply_task_vector()`, and finally into `load_state_dict()` on a new model. Those four calls show how a list of learned changes becomes a detector you can actually evaluate.
