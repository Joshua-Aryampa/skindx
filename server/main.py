"""
server/main.py
==============
SkinDx Federated Learning Server
- Global Model Store (serves swin_skin.onnx to edge nodes)
- Auto FedAvg: aggregates immediately when any edge update arrives
- No admin intervention needed

Deploy on Hugging Face Spaces (Docker SDK).
"""

import copy
import hashlib
import logging
import os
import time
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import torch
import timm
import torch.quantization
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile, Header, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# ── Config ───────────────────────────────────────────────────────────────────
NUM_CLASSES  = 23
MODEL_DIR    = Path(os.getenv("MODEL_DIR",    "./models"))
GRADIENT_DIR = Path(os.getenv("GRADIENT_DIR", "./gradients"))
ADMIN_KEY    = os.getenv("ADMIN_KEY", "change-me-in-production")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
GRADIENT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(
    title="SkinDx Federated Server",
    description="Auto-aggregating federated learning server for on-device skin diagnosis",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# ── In-memory state ───────────────────────────────────────────────────────────
class ServerState:
    version:           int            = 1
    last_aggregation:  Optional[str]  = None
    total_rounds:      int            = 0
    aggregation_lock:  threading.Lock = threading.Lock()

state = ServerState()

# ── Helpers ───────────────────────────────────────────────────────────────────

def current_onnx_path() -> Path:
    files = sorted(MODEL_DIR.glob("swin_skin_v*.onnx"))
    if files:
        state.version = int(files[-1].stem.split("_v")[-1])
        return files[-1]
    return MODEL_DIR / f"swin_skin_v{state.version}.onnx"


def model_checksum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def rebuild_pytorch_model() -> torch.nn.Module:
    base = timm.create_model(
        "swin_tiny_patch4_window7_224", pretrained=False, num_classes=NUM_CLASSES
    )
    model = torch.quantization.quantize_dynamic(
        copy.deepcopy(base), {torch.nn.Linear}, dtype=torch.qint8
    )
    model.eval()
    return model


def fedavg(global_sd: dict, client_sds: List[dict]) -> dict:
    averaged = {}
    for key in global_sd.keys():
        tensors = [cs[key].float() for cs in client_sds if key in cs]
        averaged[key] = torch.stack(tensors).mean(dim=0) if tensors else global_sd[key]
    return averaged


def run_aggregation():
    """Runs in a background thread — aggregates all pending client updates via FedAvg."""
    with state.aggregation_lock:
        pending = list(GRADIENT_DIR.glob("*.pt"))
        if not pending:
            return

        log.info(f"[FedAvg] Starting — {len(pending)} client update(s)...")

        global_model = rebuild_pytorch_model()
        pth_files = sorted(MODEL_DIR.glob("swin_skin_v*.pth"))
        if pth_files:
            sd = torch.load(pth_files[-1], map_location="cpu")
            global_model.load_state_dict(sd, strict=False)
        global_sd = global_model.state_dict()

        client_sds, loaded = [], []
        for f in pending:
            try:
                client_sds.append(torch.load(f, map_location="cpu"))
                loaded.append(f)
                log.info(f"  Loaded: {f.name}")
            except Exception as e:
                log.warning(f"  Skipping {f.name}: {e}")

        if not client_sds:
            log.error("[FedAvg] All files failed to load — aborting.")
            return

        new_sd = fedavg(global_sd, client_sds)
        global_model.load_state_dict(new_sd, strict=False)
        global_model.eval()

        state.version += 1
        new_pth  = MODEL_DIR / f"swin_skin_v{state.version}.pth"
        new_onnx = MODEL_DIR / f"swin_skin_v{state.version}.onnx"

        torch.save(new_sd, new_pth)

        dummy = torch.randn(1, 3, 224, 224)
        torch.onnx.export(
            global_model, dummy, str(new_onnx),
            opset_version=14,
            input_names=["image"], output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
            do_constant_folding=True,
        )

        for f in loaded:
            f.unlink()

        state.total_rounds    += 1
        state.last_aggregation = datetime.utcnow().isoformat()
        log.info(f"[FedAvg] Complete — global model is now v{state.version}  (round {state.total_rounds})")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    path = current_onnx_path()
    return {
        "status":           "ok",
        "model_version":    state.version,
        "total_rounds":     state.total_rounds,
        "last_aggregation": state.last_aggregation,
        "model_ready":      path.exists(),
        "timestamp":        datetime.utcnow().isoformat(),
    }


@app.get("/model/version")
def model_version():
    path = current_onnx_path()
    if not path.exists():
        raise HTTPException(404, "No model on server yet.")
    return {
        "version":      state.version,
        "filename":     path.name,
        "size_mb":      round(path.stat().st_size / 1e6, 2),
        "checksum_md5": model_checksum(path),
        "last_aggregation": state.last_aggregation,
    }


@app.get("/model/latest")
def download_model():
    """Edge nodes call this to pull the current global ONNX model."""
    path = current_onnx_path()
    if not path.exists():
        raise HTTPException(404, "No model available yet.")
    log.info(f"Model download — v{state.version}")
    return FileResponse(
        path=str(path),
        media_type="application/octet-stream",
        filename=f"swin_skin_v{state.version}.onnx",
    )


@app.post("/model/upload")
async def upload_initial_model(
    file: UploadFile = File(...),
    x_admin_key: str = Header(...),
):
    """One-time bootstrap: upload the initial swin_skin.onnx to the server."""
    if x_admin_key != ADMIN_KEY:
        raise HTTPException(403, "Invalid admin key.")
    contents = await file.read()
    path = MODEL_DIR / f"swin_skin_v{state.version}.onnx"
    with open(path, "wb") as f:
        f.write(contents)
    log.info(f"Initial model uploaded — {len(contents)/1e6:.1f} MB → {path.name}")
    return {"message": "Model uploaded.", "version": state.version}


@app.post("/gradients/submit")
async def submit_gradients(
    background_tasks: BackgroundTasks,
    client_id: str,
    weights_file: UploadFile = File(...),
):
    """
    Edge node submits its locally-updated model weights after every 10 predictions.
    Server saves the file then immediately triggers FedAvg in the background.
    """
    contents = await weights_file.read()
    save_path = GRADIENT_DIR / f"client_{client_id}_{int(time.time())}.pt"
    with open(save_path, "wb") as f:
        f.write(contents)
    log.info(f"Update received — client={client_id}  size={len(contents)/1e3:.1f} KB")

    background_tasks.add_task(run_aggregation)

    return {
        "message":         "Update received. Aggregation triggered automatically.",
        "client_id":       client_id,
        "current_version": state.version,
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=7860, reload=False)
