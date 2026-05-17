"""
edge_client/edge_client.py
==========================
SkinDx Edge Client
- Loads TorchScript Lite (.ptl) model locally for inference
- Counts predictions; every SUBMIT_EVERY predictions, sends weights to server
- Polls server every POLL_INTERVAL seconds for a newer global model
- Stores all predictions locally in a JSON log

Usage:
    python edge_client.py path/to/image.jpg

Requirements:
    pip install torch timm Pillow numpy requests
"""

import copy
import json
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
import torch
import torch.quantization
import timm
from domain_translator import DomainTranslator
from PIL import Image

# ── Config ────────────────────────────────────────────────────────────────────
SERVER_URL    = os.getenv("SERVER_URL",    "https://joshwonder-skindx-server.hf.space")
CLIENT_ID     = os.getenv("CLIENT_ID",    "edge-device-01")
MODEL_PATH    = Path(os.getenv("MODEL_PATH",   "./models/swin_skin.ptl"))
WEIGHTS_PATH  = Path(os.getenv("WEIGHTS_PATH", "./models/local_weights.pth"))
LOG_PATH      = Path(os.getenv("LOG_PATH",     "./predictions_log.json"))
SUBMIT_EVERY  = int(os.getenv("SUBMIT_EVERY",  "10"))
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "300"))
IMG_SIZE      = 224
NUM_CLASSES   = 23

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

CLASS_NAMES = [
    "Acne and Rosacea Photos",
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
    "Atopic Dermatitis Photos",
    "Bullous Disease Photos",
    "Cellulitis Impetigo and other Bacterial Infections",
    "Eczema Photos",
    "Exanthems and Drug Eruptions",
    "Hair Loss Photos Alopecia and other Hair Diseases",
    "Herpes HPV and other STDs Photos",
    "Light Diseases and Disorders of Pigmentation",
    "Lupus and other Connective Tissue diseases",
    "Melanoma Skin Cancer Nevi and Moles",
    "Nail Fungus and other Nail Disease",
    "Poison Ivy Photos and other Contact Dermatitis",
    "Psoriasis pictures Lichen Planus and related diseases",
    "Scabies Lyme Disease and other Infestations and Bites",
    "Seborrheic Keratoses and other Benign Tumors",
    "Systemic Disease",
    "Tinea Ringworm Candidiasis and other Fungal Infections",
    "Urticaria Hives",
    "Vascular Tumors",
    "Vasculitis Photos",
    "Warts Molluscum and other Viral Infections",
]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ── Model management ──────────────────────────────────────────────────────────

def download_model_from_server():
    """Pull the latest .ptl model from the cloud server."""
    try:
        log.info(f"Downloading model from {SERVER_URL}/model/latest ...")
        r = requests.get(f"{SERVER_URL}/model/latest", timeout=120, stream=True)
        r.raise_for_status()
        with open(MODEL_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        log.info(f"Model saved → {MODEL_PATH}  ({MODEL_PATH.stat().st_size/1e6:.1f} MB)")
        return True
    except Exception as e:
        log.error(f"Model download failed: {e}")
        return False


def load_torchscript_model():
    """Load the TorchScript Lite model for inference."""
    if not MODEL_PATH.exists():
        log.info("No local model found — downloading from server...")
        if not download_model_from_server():
            raise RuntimeError("Cannot obtain model. Check SERVER_URL or place swin_skin.ptl in ./models/")
    log.info(f"Loading TorchScript model: {MODEL_PATH}")
    model = torch.jit.load(str(MODEL_PATH), map_location="cpu")
    model.eval()
    log.info("Model loaded ✓")
    return model


def get_server_version() -> int:
    try:
        r = requests.get(f"{SERVER_URL}/model/version", timeout=10)
        r.raise_for_status()
        return int(r.json()["version"])
    except Exception:
        return -1


# ── Local PyTorch model (for weight submission) ───────────────────────────────

def build_local_pytorch_model() -> torch.nn.Module:
    base  = timm.create_model(
        "swin_tiny_patch4_window7_224", pretrained=False, num_classes=NUM_CLASSES
    )
    model = torch.quantization.quantize_dynamic(
        copy.deepcopy(base), {torch.nn.Linear}, dtype=torch.qint8
    )
    model.eval()
    return model


def load_local_weights(model: torch.nn.Module) -> torch.nn.Module:
    if WEIGHTS_PATH.exists():
        sd = torch.load(WEIGHTS_PATH, map_location="cpu")
        model.load_state_dict(sd, strict=False)
        log.info("Local weights loaded from disk.")
    return model


def save_local_weights(model: torch.nn.Module):
    torch.save(model.state_dict(), WEIGHTS_PATH)


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess(image_path: str) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr).unsqueeze(0)   # shape: (1, 3, 224, 224)


# ── Inference ─────────────────────────────────────────────────────────────────

def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def predict(model, image_path: str) -> dict:
    inp = preprocess(image_path)
    with torch.no_grad():
        logits = model(inp)[0].numpy()   # shape: (23,)

    probs   = softmax(logits)
    top5    = np.argsort(probs)[::-1][:5]

    return {
        "predicted_class": CLASS_NAMES[top5[0]],
        "confidence":      float(round(probs[top5[0]] * 100, 2)),
        "top5": [
            {"class": CLASS_NAMES[i], "probability": float(round(probs[i] * 100, 2))}
            for i in top5
        ],
        "timestamp":  datetime.utcnow().isoformat(),
        "image_path": str(image_path),
    }


# ── Local storage ─────────────────────────────────────────────────────────────

def load_log() -> list:
    if LOG_PATH.exists():
        with open(LOG_PATH) as f:
            return json.load(f)
    return []


def save_log(entries: list):
    with open(LOG_PATH, "w") as f:
        json.dump(entries, f, indent=2)


# ── Weight submission ─────────────────────────────────────────────────────────

def submit_weights_to_server(model: torch.nn.Module):
    """Serialize current local weights and POST to server."""
    try:
        import io
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        buf.seek(0)
        log.info(f"Submitting weights to server (client_id={CLIENT_ID})...")
        r = requests.post(
            f"{SERVER_URL}/gradients/submit",
            params={"client_id": CLIENT_ID},
            files={"weights_file": ("weights.pt", buf, "application/octet-stream")},
            timeout=60,
        )
        r.raise_for_status()
        log.info(f"Submission accepted: {r.json()['message']}")
    except Exception as e:
        log.error(f"Weight submission failed: {e}")


# ── Background model poller ───────────────────────────────────────────────────

class ModelPoller(threading.Thread):
    """
    Checks every POLL_INTERVAL seconds if a newer global model is available.
    Sets needs_reload flag so the main loop can reload.
    """
    def __init__(self, current_version_ref: list):
        super().__init__(daemon=True)
        self.current_version_ref = current_version_ref
        self.needs_reload = False

    def run(self):
        while True:
            time.sleep(POLL_INTERVAL)
            server_v = get_server_version()
            if server_v > self.current_version_ref[0]:
                log.info(f"New global model available: v{server_v} (local: v{self.current_version_ref[0]})")
                if download_model_from_server():
                    self.current_version_ref[0] = server_v
                    self.needs_reload = True
                    log.info("New model downloaded. Will reload on next prediction.")


# ── Main EdgeClient class ─────────────────────────────────────────────────────

class EdgeClient:
    def __init__(self):
        self.model        = load_torchscript_model()
        self.local_model  = load_local_weights(build_local_pytorch_model())
        self.translator   = DomainTranslator()
        self.log_entries  = load_log()
        self.pred_count   = 0
        self.version_ref  = [get_server_version()]
        self.poller       = ModelPoller(self.version_ref)
        self.poller.start()
        log.info(f"EdgeClient ready. Submitting weights every {SUBMIT_EVERY} predictions.")

    def _maybe_reload_model(self):
        """Reload TorchScript model if a newer one was downloaded."""
        if self.poller.needs_reload:
            log.info("Reloading model with new global weights...")
            self.model = load_torchscript_model()
            self.poller.needs_reload = False

    def run_prediction(self, image_path: str) -> dict:
        self._maybe_reload_model()

        # Logic Fix: Check if image is already an avatar to prevent double-translation
        if "_avatar" in Path(image_path).name:
            log.info("Image already translated. Proceeding to prediction.")
            translated_path = image_path
        else:
            try:
                translated_path = self.translator.translate(image_path)
                log.info(f"Domain translation complete → {translated_path}")
            except Exception as e:
                log.warning(f"Domain translation failed ({e}) — using raw image")
                translated_path = image_path

        result = predict(self.model, translated_path)
        self.pred_count += 1
        result["prediction_number"] = self.pred_count

        # Store locally
        self.log_entries.append(result)
        save_log(self.log_entries)

        log.info(
            f"[{self.pred_count}] {result['predicted_class']}  "
            f"({result['confidence']:.1f}%)"
        )

        # Every SUBMIT_EVERY predictions, send weights to server
        if self.pred_count % SUBMIT_EVERY == 0:
            log.info(f"Reached {self.pred_count} predictions — submitting weights...")
            submit_weights_to_server(self.local_model)

        return result


# ── CLI entrypoint ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    client = EdgeClient()

    if len(sys.argv) > 1:
        result = client.run_prediction(sys.argv[1])
        print(json.dumps(result, indent=2))
    else:
        print("Usage: python edge_client.py <path_to_image>")
        print("Or import EdgeClient and call client.run_prediction(image_path)")