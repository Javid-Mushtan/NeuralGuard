"""
NeuralGuard - Phase 0 experiment
================================

Experiment A  (AI / weight-space):
  1. Train a BASE model on Normal + 2 old attacks.
  2. A NEW attack appears. Fine-tune on it -> the model forgets old attacks.
  3. Extract the "task vector" (finetuned - base) and add it back with
     different strengths (alpha). Find the alpha that learns the new
     attack while still remembering the old ones.

Experiment B  (security):
  4. Sign every model (SHA-256 + HMAC).
  5. Secretly change ONE weight -> does accuracy notice? does the hash notice?
  6. Attacker also rewrites the stored hash -> does the HMAC still catch it?
  7. Weight-anomaly report: which layer was changed?

Run:  python run_phase0.py
"""
import copy
import json
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from neuralguard.data import NEW_CLASS, OLD_CLASSES, load_data
from neuralguard.integrity import ModelRegistry, sha256_file
from neuralguard.model import MLP
from neuralguard.train import evaluate, train
from neuralguard.weightspace import apply_task_vector, layer_change_report, task_vector

SEED = 0
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
OUT, CKPT = Path("outputs"), Path("checkpoints")
OUT.mkdir(exist_ok=True)
CKPT.mkdir(exist_ok=True)


def line(title=""):
    print("\n" + "=" * 70 + (f"\n{title}\n" + "=" * 70 if title else ""))


def show(name, m, classes):
    per = "  ".join(f"{c}={v:.2f}" for c, v in zip(classes, m["per_class_f1"]))
    print(f"{name:<28} old-attacks F1={m['old_f1']:.3f}  new-attack F1={m['new_f1']:.3f}"
          f"\n{'':<28} per class: {per}")


def model_from(sd, n_in, n_cls):
    m = MLP(n_in, n_cls)
    m.load_state_dict(sd)
    return m


# ----------------------------------------------------------------------------
line("STEP 1: Load data")
d = load_data(seed=SEED)
classes, n_in, n_cls = d["classes"], d["X_train"].shape[1], len(d["classes"])
Xtr, ytr, Xte, yte = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
print(f"Source  : {d['source']}")
print(f"Train   : {len(ytr)} flows | Test: {len(yte)} flows | Features: {n_in}")
print(f"Old classes: {[classes[i] for i in OLD_CLASSES]} | NEW attack: {classes[NEW_CLASS]}")

# ----------------------------------------------------------------------------
line("STEP 2: Reference model (sees ALL attacks from day one = best case)")
joint = train(MLP(n_in, n_cls), Xtr, ytr, n_cls, epochs=20, seed=SEED)
m_joint = evaluate(joint, Xte, yte, n_cls)
show("Joint (upper bound)", m_joint, classes)

# ----------------------------------------------------------------------------
line(f"STEP 3: BASE model (never sees {classes[NEW_CLASS]})")
old_mask = np.isin(ytr, OLD_CLASSES)
base = train(MLP(n_in, n_cls), Xtr[old_mask], ytr[old_mask], n_cls, epochs=20, seed=SEED)
m_base = evaluate(base, Xte, yte, n_cls)
show("Base", m_base, classes)

# ----------------------------------------------------------------------------
line(f"STEP 4: New attack appears -> plain fine-tuning on Normal + {classes[NEW_CLASS]}")
new_mask = np.isin(ytr, [0, NEW_CLASS])  # only normal traffic + the new attack
finetuned = train(copy.deepcopy(base), Xtr[new_mask], ytr[new_mask], n_cls,
                  epochs=15, lr=1e-3, seed=SEED + 1)
m_ft = evaluate(finetuned, Xte, yte, n_cls)
show("Fine-tuned", m_ft, classes)
print(f"\n-> Forgetting: old-attack F1 dropped {m_base['old_f1']:.3f} -> {m_ft['old_f1']:.3f}")

# ----------------------------------------------------------------------------
line("STEP 5: WEIGHT-SPACE PROGRAMMING - task vector = finetuned - base")
base_sd, ft_sd = base.state_dict(), finetuned.state_dict()
tv = task_vector(base_sd, ft_sd)
alphas = np.round(np.arange(0.0, 1.51, 0.1), 2)
sweep = []
for a in alphas:
    m = evaluate(model_from(apply_task_vector(base_sd, tv, a), n_in, n_cls), Xte, yte, n_cls)
    hm = 2 * m["old_f1"] * m["new_f1"] / (m["old_f1"] + m["new_f1"] + 1e-12)
    sweep.append({"alpha": float(a), **m, "balance": hm})
    print(f"alpha={a:.1f}  old F1={m['old_f1']:.3f}  new F1={m['new_f1']:.3f}  balance={hm:.3f}")

best = max(sweep, key=lambda r: r["balance"])
merged_sd = apply_task_vector(base_sd, tv, best["alpha"])
merged = model_from(merged_sd, n_in, n_cls)
print(f"\n-> Best alpha = {best['alpha']} (balance = harmonic mean of old & new F1)")
show(f"Merged (alpha={best['alpha']})", best, classes)

print("\nWhich layers did the new skill change the most?")
tv_report = layer_change_report(base_sd, ft_sd)
for r in tv_report:
    print(f"  {r['layer']:<16} relative change = {r['relative_change']:.3f}")

# ----------------------------------------------------------------------------
line("STEP 6: SECURITY - save and sign every model (SHA-256 + HMAC)")
reg = ModelRegistry(CKPT / "manifest.json")
for name, model in [("base", base), ("finetuned", finetuned), ("merged", merged)]:
    p = CKPT / f"{name}.pt"
    torch.save(model.state_dict(), p)
    reg.register(name, p, note=f"phase0 seed={SEED}")
    print(f"  signed {p}  sha256={reg.entries[name]['sha256'][:16]}...")

# Keep a read-only backup of every trusted file (used later to roll back)
BACKUP = CKPT / "trusted_backup"
BACKUP.mkdir(exist_ok=True)
for name in ["base", "finetuned", "merged"]:
    shutil.copy2(CKPT / f"{name}.pt", BACKUP / f"{name}.pt")

print("\nVerifying all trusted models:")
for name in ["base", "finetuned", "merged"]:
    print(f"  {name:<10} -> {reg.verify(name)['status']}")

# ----------------------------------------------------------------------------
line("STEP 7: ATTACK 1 - secretly change ONE weight in the deployed model")
tampered_sd = {k: v.clone() for k, v in merged_sd.items()}
tampered_sd["head.weight"][NEW_CLASS, 0] += 0.05  # one tiny change
tampered_path = CKPT / "merged.pt"                 # overwrite the deployed file!
torch.save(tampered_sd, tampered_path)

m_tamp = evaluate(model_from(tampered_sd, n_in, n_cls), Xte, yte, n_cls)
print(f"  Accuracy before: {best['accuracy']:.4f}  after: {m_tamp['accuracy']:.4f}"
      f"  (difference {abs(best['accuracy'] - m_tamp['accuracy']):.4f})")
print("  -> Performance monitoring alone would probably MISS this.")
v1 = reg.verify("merged")
print(f"  Integrity check: {v1['status']}")
print(f"    expected {v1['expected_sha256']}  got {v1['actual_sha256']}")

# ----------------------------------------------------------------------------
line("STEP 8: ATTACK 2 - attacker ALSO rewrites the stored hash in the manifest")
attacker_view = ModelRegistry(CKPT / "manifest.json", key=reg.key)
attacker_view.entries["merged"]["sha256"] = sha256_file(tampered_path)  # forged hash
v2 = attacker_view.verify("merged")
print(f"  Integrity check: {v2['status']}")
print("  -> SHA-256 alone was fooled, but the HMAC needs the secret key, so it still catches it.")

# ----------------------------------------------------------------------------
line("STEP 9: WEIGHT ANOMALY - which layer was changed?")
anomaly = layer_change_report(merged_sd, tampered_sd)
for r in anomaly:
    flag = "  <-- CHANGED" if r["n_changed"] else ""
    print(f"  {r['layer']:<16} changed {r['n_changed']:>4}/{r['n_params']:<5} weights"
          f"  max change={r['max_abs_change']:.4f}{flag}")

# Self-healing preview: restore the exact trusted file from the backup
shutil.copy2(BACKUP / "merged.pt", tampered_path)
print(f"\n  Rolled back to trusted weights -> {reg.verify('merged')['status']}")

# ----------------------------------------------------------------------------
line("STEP 10: Save plot + results")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axes[0]
ax.plot(alphas, [r["old_f1"] for r in sweep], "o-", label="Old attacks F1 (remembering)")
ax.plot(alphas, [r["new_f1"] for r in sweep], "s-", label=f"New attack F1 ({classes[NEW_CLASS]})")
ax.plot(alphas, [r["balance"] for r in sweep], "--", color="gray", label="Balance")
ax.axhline(m_joint["macro_f1"], color="green", ls=":", label="Joint model (best case)")
ax.axvline(best["alpha"], color="red", ls=":", label=f"Best alpha = {best['alpha']}")
ax.set_xlabel("alpha  (how much of the new-attack 'skill' we add)")
ax.set_ylabel("F1 score")
ax.set_title("Task arithmetic: base + alpha x task_vector")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=8, loc="lower center")
ax.grid(alpha=0.3)

ax = axes[1]
ax.bar([r["layer"] for r in tv_report], [r["relative_change"] for r in tv_report], color="#4C78A8")
ax.set_title("Where does the new skill live? (relative change per layer)")
ax.set_ylabel("||task vector|| / ||base weights||")
ax.tick_params(axis="x", rotation=30)
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(OUT / "phase0_task_vector.png", dpi=130)

results = {
    "data_source": d["source"], "classes": classes, "seed": SEED,
    "joint": m_joint, "base": m_base, "finetuned": m_ft,
    "alpha_sweep": sweep, "best_alpha": best["alpha"],
    "task_vector_layers": tv_report,
    "tamper": {"attack1": v1["status"], "attack2": v2["status"],
               "accuracy_change": abs(best["accuracy"] - m_tamp["accuracy"])},
}
(OUT / "phase0_results.json").write_text(json.dumps(results, indent=2))
print(f"  Plot    -> {OUT / 'phase0_task_vector.png'}")
print(f"  Results -> {OUT / 'phase0_results.json'}")
line()
print("Phase 0 complete.")
