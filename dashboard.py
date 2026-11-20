
"""Local dashboard and API for saved NeuralGuard experiments."""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent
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

