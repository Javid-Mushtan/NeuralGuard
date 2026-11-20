"""
NeuralGuard - Phase 1: Graph Neural Network intrusion detector
==============================================================

RQ1: Does seeing the network as a GRAPH beat looking at one connection at a time?

Experiment A - Compare 3 detectors (3 random seeds each):
    FlowMLP (one connection) | FlowMLP + host counts | EGraphSAGE (GNN)
Experiment B - Stealth sweep: as attacks get stealthier per-connection,
    which detector keeps working?
Experiment C - Does Phase 0's task arithmetic also work on the GNN?
Experiment D - Sign the GNN checkpoint (reuses Phase 0 integrity tools).

Run:  python run_phase1.py
"""
import copy
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from neuralguard.data import NEW_CLASS, OLD_CLASSES
from neuralguard.gnn import EGraphSAGE, FlowMLP
from neuralguard.graph_data import keep_classes, make_graph_dataset
from neuralguard.integrity import ModelRegistry
from neuralguard.train_graph import count_params, evaluate_graph, train_graph
from neuralguard.weightspace import apply_task_vector, task_vector

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
OUT, CKPT = Path("outputs"), Path("checkpoints")
OUT.mkdir(exist_ok=True)
CKPT.mkdir(exist_ok=True)

SEEDS = [0, 1, 2]
STEALTH_LEVELS = [0.0, 0.25, 0.5, 0.75]
MAIN_STEALTH = 0.5
N_CLS, D_EDGE = 4, 10
MODELS = {
    "FlowMLP": lambda: FlowMLP(D_EDGE, N_CLS),
    "FlowMLP+hoststats": lambda: FlowMLP(D_EDGE, N_CLS, use_host_stats=True),
    "GNN (E-GraphSAGE)": lambda: EGraphSAGE(D_EDGE, N_CLS),
}


def line(title=""):
    print("\n" + "=" * 74 + (f"\n{title}\n" + "=" * 74 if title else ""))


# ----------------------------------------------------------------------------
line("EXPERIMENT A + B: 3 detectors x 4 stealth levels x 3 seeds")
runs = []  # one row per (stealth, seed, model)
for stealth in STEALTH_LEVELS:
    for seed in SEEDS:
        train_w, test_w, classes = make_graph_dataset(seed=seed, stealth=stealth)
        for name, make in MODELS.items():
            torch.manual_seed(seed)
            model = make()
            t0 = time.time()
            train_graph(model, train_w, N_CLS, epochs=30, seed=seed)
            m = evaluate_graph(model, test_w, N_CLS)
            runs.append({"stealth": stealth, "seed": seed, "model": name,
                         "params": count_params(model), "train_sec": time.time() - t0, **m})
    print(f"  stealth={stealth:.2f} done")


def summary(stealth, name, key="macro_f1"):
    vals = [r[key] for r in runs if r["stealth"] == stealth and r["model"] == name]
    return float(np.mean(vals)), float(np.std(vals))


print(f"\nMain result (stealth={MAIN_STEALTH}: half of attack flows look normal on their own)")
print(f"{'Model':<20}{'macro-F1':>16}{'params':>9}{'train s':>9}   per-class F1 (mean)")
for name in MODELS:
    mu, sd = summary(MAIN_STEALTH, name)
    rows = [r for r in runs if r["stealth"] == MAIN_STEALTH and r["model"] == name]
    per = np.mean([r["per_class_f1"] for r in rows], 0)
    per_s = " ".join(f"{c[:5]}={v:.2f}" for c, v in zip(classes, per))
    print(f"{name:<20}{mu:>9.3f} +/- {sd:.3f}{rows[0]['params']:>9}"
          f"{np.mean([r['train_sec'] for r in rows]):>9.1f}   {per_s}")

print("\nStealth sweep (macro-F1 mean over seeds):")
print(f"{'stealth':<10}" + "".join(f"{n:>22}" for n in MODELS))
for s in STEALTH_LEVELS:
    print(f"{s:<10}" + "".join(f"{summary(s, n)[0]:>22.3f}" for n in MODELS))

# ----------------------------------------------------------------------------
line("EXPERIMENT C: task arithmetic on the GNN (same idea as Phase 0)")
train_w, test_w, classes = make_graph_dataset(seed=0, stealth=MAIN_STEALTH)
old_w = [keep_classes(w, OLD_CLASSES) for w in train_w]   # PortScan never existed
new_w = [keep_classes(w, [0, NEW_CLASS]) for w in train_w]  # only Normal + PortScan

torch.manual_seed(0)
base = train_graph(EGraphSAGE(D_EDGE, N_CLS), old_w, N_CLS, epochs=30, seed=0)
finetuned = train_graph(copy.deepcopy(base), new_w, N_CLS, epochs=15, lr=1e-3, seed=1)
m_base = evaluate_graph(base, test_w, N_CLS)
m_ft = evaluate_graph(finetuned, test_w, N_CLS)
print(f"Base GNN        old F1={m_base['old_f1']:.3f}  new F1={m_base['new_f1']:.3f}")
print(f"Fine-tuned GNN  old F1={m_ft['old_f1']:.3f}  new F1={m_ft['new_f1']:.3f}"
      f"   <- forgetting: {m_base['old_f1'] - m_ft['old_f1']:+.3f}")

base_sd, tv = base.state_dict(), task_vector(base.state_dict(), finetuned.state_dict())
sweep, probe = [], EGraphSAGE(D_EDGE, N_CLS)
for a in np.round(np.arange(0, 1.51, 0.1), 2):
    probe.load_state_dict(apply_task_vector(base_sd, tv, a))
    m = evaluate_graph(probe, test_w, N_CLS)
    bal = 2 * m["old_f1"] * m["new_f1"] / (m["old_f1"] + m["new_f1"] + 1e-12)
    sweep.append({"alpha": float(a), **m, "balance": bal})
    print(f"  alpha={a:.1f}  old F1={m['old_f1']:.3f}  new F1={m['new_f1']:.3f}  balance={bal:.3f}")
best = max(sweep, key=lambda r: r["balance"])
good = [r["alpha"] for r in sweep if r["balance"] >= 0.9 * best["balance"]]
print(f"-> Best alpha={best['alpha']}  old F1={best['old_f1']:.3f}  new F1={best['new_f1']:.3f}")
print(f"-> 'Good' alpha range (within 90% of best): {min(good)} - {max(good)}"
      f"  (compare with Phase 0's MLP: narrow windows = fragile merging)")

# ----------------------------------------------------------------------------
line("EXPERIMENT D: sign the GNN checkpoints")
reg = ModelRegistry(CKPT / "manifest.json")
probe.load_state_dict(apply_task_vector(base_sd, tv, best["alpha"]))
for name, model in [("gnn_base", base), ("gnn_merged", probe)]:
    p = CKPT / f"{name}.pt"
    torch.save(model.state_dict(), p)
    reg.register(name, p, note="phase1")
    print(f"  {name:<11} signed -> verify: {reg.verify(name)['status']}")

# ----------------------------------------------------------------------------
line("Saving plot + results")
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
colors = ["#9E9E9E", "#F58518", "#4C78A8"]

x = np.arange(len(classes))
for i, (name, c) in enumerate(zip(MODELS, colors)):
    rows = [r for r in runs if r["stealth"] == MAIN_STEALTH and r["model"] == name]
    per = np.array([r["per_class_f1"] for r in rows])
    ax[0].bar(x + (i - 1) * 0.27, per.mean(0), 0.27, yerr=per.std(0), capsize=3,
              color=c, label=f"{name} (macro {per.mean():.2f})")
ax[0].set_xticks(x, classes)
ax[0].set_ylim(0, 1.1)
ax[0].set_ylabel("F1 (mean +/- std, 3 seeds)")
ax[0].set_title(f"A. Per-class F1 at stealth={MAIN_STEALTH}")
ax[0].legend(fontsize=8, loc="lower left")
ax[0].grid(alpha=0.3, axis="y")

for name, c in zip(MODELS, colors):
    mus = np.array([summary(s, name) for s in STEALTH_LEVELS])
    ax[1].errorbar(STEALTH_LEVELS, mus[:, 0], yerr=mus[:, 1], marker="o", capsize=3, color=c, label=name)
ax[1].set_xlabel("stealth (fraction of attack flows that look normal alone)")
ax[1].set_ylabel("macro-F1")
ax[1].set_title("B. Who survives stealthier attacks?")
ax[1].set_ylim(0, 1.05)
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)

al = [r["alpha"] for r in sweep]
ax[2].plot(al, [r["old_f1"] for r in sweep], "o-", label="Old attacks F1")
ax[2].plot(al, [r["new_f1"] for r in sweep], "s-", label=f"New attack F1 ({classes[NEW_CLASS]})")
ax[2].plot(al, [r["balance"] for r in sweep], "--", color="gray", label="Balance")
ax[2].axvline(best["alpha"], color="red", ls=":", label=f"best alpha={best['alpha']}")
ax[2].set_xlabel("alpha")
ax[2].set_title("C. Task arithmetic on the GNN")
ax[2].set_ylim(0, 1.05)
ax[2].legend(fontsize=8, loc="lower center")
ax[2].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "phase1_gnn.png", dpi=130)

(OUT / "phase1_results.json").write_text(json.dumps({
    "seeds": SEEDS, "stealth_levels": STEALTH_LEVELS, "runs": runs,
    "task_arithmetic": {"base": m_base, "finetuned": m_ft, "sweep": sweep,
                        "best_alpha": best["alpha"], "good_alpha_range": [min(good), max(good)]},
}, indent=2))
print(f"  Plot    -> {OUT / 'phase1_gnn.png'}\n  Results -> {OUT / 'phase1_results.json'}")
line()
print("Phase 1 complete.")
