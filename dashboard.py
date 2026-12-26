
"""Local dashboard and API for saved NeuralGuard experiments."""
import json
import shutil
import threading
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from neuralguard.data import load_data
from neuralguard.integrity import ModelRegistry, sha256_file
from neuralguard.model import MLP
from neuralguard.train import evaluate
from neuralguard.weightspace import layer_change_report

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoints"
KEY_FILE = ROOT / "keys" / "hmac.key"
MLP_LAYERS = ["body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias", "head.weight", "head.bias"]
_sandbox_lock = threading.Lock()
PHASES = {
    "phase0": "Weight editing and checkpoint integrity",
    "phase1": "Traffic graph detector",
    "phase2": "Self-supervised pretraining",
    "phase3": "Weight-space adaptation",
    "phase4_5": "Model zoo and Weight Guardian",
    "phase6": "Recovery and federated updates",
    "flow_benchmark": "Timestamped traffic CSV",
}
CHARTS = {"phase0": "phase0_task_vector.png", "phase1": "phase1_gnn.png"}
app = FastAPI(title="NeuralGuard")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "dashboard.html")


@app.get("/api/experiments")
def experiments():
    return [dict(id=phase, title=title, runs=[
        mode for mode in ("full", "quick") if _report(phase, mode).is_file()
    ]) for phase, title in PHASES.items()]


def _report(phase, mode):
    suffix = "_quick" if mode == "quick" else ""
    return ROOT / "outputs" / f"{phase}{suffix}_results.json"


@app.get("/api/experiments/{phase}/{mode}")
def experiment(phase: str, mode: str):
    if phase not in PHASES or mode not in ("full", "quick"):
        raise HTTPException(404, "Unknown experiment")
    try:
        return json.loads(_report(phase, mode).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise HTTPException(404, "Run the experiment first") from None
    except (ValueError, UnicodeError):
        raise HTTPException(503, "The report is unavailable or being written") from None


@app.get("/api/charts/{phase}")
def chart(phase: str):
    if phase not in CHARTS:
        raise HTTPException(404, "No chart for this phase")
    file = ROOT / "outputs" / CHARTS[phase]
    if not file.is_file():
        raise HTTPException(404, "Run the experiment first")
    return FileResponse(file, media_type="image/png")


# ---------------------------------------------------------------- live integrity lab
def _registry(manifest):
    if not manifest.is_file() or not KEY_FILE.is_file():
        raise HTTPException(404, "Run run_phase0.py first to create signed checkpoints")
    return ModelRegistry(manifest, key=KEY_FILE.read_bytes())


def _checkpoint_path(entry):
    path = Path(entry["file"].replace("\\", "/"))
    return path if path.is_absolute() else ROOT / path


@app.get("/api/integrity")
def integrity():
    """Verify every signed checkpoint against its stored SHA-256 and HMAC."""
    registry = _registry(CKPT / "manifest.json")
    rows = []
    for name, entry in registry.entries.items():
        path = _checkpoint_path(entry)
        status = registry.verify(name, path)["status"] if path.is_file() else "MISSING"
        rows.append(dict(name=name, file=entry["file"], status=status, sha256=entry["sha256"][:16],
                         registered_at=entry.get("registered_at", ""), note=entry.get("note", "")))
    return rows


@lru_cache(maxsize=1)
def _phase0_data():
    return load_data(seed=0)


def _score(weights):
    data = _phase0_data()
    model = MLP(data["X_train"].shape[1], len(data["classes"]))
    model.load_state_dict(weights)
    result = evaluate(model, data["X_test"], data["y_test"], len(data["classes"]))
    return {key: result[key] for key in ("accuracy", "macro_f1", "old_f1", "new_f1")}


class TamperRequest(BaseModel):
    layer: str = "head.weight"
    amount: float = Field(0.05, ge=-5, le=5)


@app.post("/api/integrity/tamper-demo")
def tamper_demo(request: TamperRequest):
    """Tamper with a SANDBOX copy of merged.pt, run every check, then roll back."""
    if request.layer not in MLP_LAYERS:
        raise HTTPException(422, "Unknown layer")
    source = CKPT / "merged.pt"
    if not source.is_file():
        raise HTTPException(404, "Run run_phase0.py first to create merged.pt")
    with _sandbox_lock:
        sandbox = CKPT / "sandbox"
        sandbox.mkdir(parents=True, exist_ok=True)
        trusted, deployed = sandbox / "trusted.pt", sandbox / "deployed.pt"
        shutil.copy2(source, trusted)
        shutil.copy2(source, deployed)
        manifest = sandbox / "manifest.json"
        manifest.unlink(missing_ok=True)
        registry = _registry_for_sandbox(manifest)
        registry.register("demo", deployed, note="dashboard sandbox copy")
        steps = [dict(step="Sign a copy of the deployed model", status=registry.verify("demo")["status"])]

        weights = torch.load(deployed, map_location="cpu", weights_only=True)
        original = {name: tensor.clone() for name, tensor in weights.items()}
        weights[request.layer].view(-1)[0] += request.amount
        torch.save(weights, deployed)
        before, after = _score(original), _score(weights)
        steps.append(dict(step=f"Attacker adds {request.amount:+.2f} to one weight in {request.layer}",
                          status=registry.verify("demo")["status"]))

        forged = ModelRegistry(manifest, key=registry.key)
        forged.entries["demo"]["sha256"] = sha256_file(deployed)
        steps.append(dict(step="Attacker also rewrites the stored SHA-256", status=forged.verify("demo")["status"]))

        changes = [row for row in layer_change_report(original, weights) if row["n_changed"]]
        shutil.copy2(trusted, deployed)
        steps.append(dict(step="Roll back from the trusted backup", status=registry.verify("demo")["status"]))
    return dict(steps=steps, before=before, after=after, changes=changes)


def _registry_for_sandbox(manifest):
    if not KEY_FILE.is_file():
        raise HTTPException(404, "Run run_phase0.py first to create the signing key")
    return ModelRegistry(manifest, key=KEY_FILE.read_bytes())

