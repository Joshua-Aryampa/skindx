# SkinDx — Federated On-Device Skin Diagnosis System

```
Cloud Server (HF Spaces)          Edge Device (Windows / Android)
┌──────────────────────────┐       ┌──────────────────────────────┐
│  FastAPI                 │       │  EdgeClient                  │
│  ├── /model/latest  ◄────┼───────┼── polls every 5 min          │
│  ├── /model/version      │       │                              │
│  └── /gradients/submit ◄─┼───────┼── every 10 predictions       │
│                          │       │                              │
│  FedAvg (auto-triggered) │       │  ONNX Runtime (local infer)  │
│  └── new global model ───┼──────►│  └── swin_tiny INT8          │
└──────────────────────────┘       └──────────────────────────────┘
```

## Project Structure

```
skin-federated/
├── model_export/
│   └── export_to_onnx.py       # Step 1: convert .pth → .onnx
├── server/
│   ├── main.py                  # FastAPI server (HF Spaces)
│   ├── requirements.txt
│   ├── Dockerfile
│   └── README.md
├── edge_client/
│   └── edge_client.py           # Runs on Windows/Android
└── demo/
    ├── app.py                   # Gradio web UI (Windows demo)
    └── requirements.txt
```

---

## Step 1 — Export your model to ONNX

```bash
cd model_export
pip install timm torch onnx onnxruntime
python export_to_onnx.py --weights ../swin_dynamic_int8.pth --out swin_skin.onnx
```

This produces `swin_skin.onnx` (~110 MB). Keep this file.

---

## Step 2 — Deploy the Cloud Server on Hugging Face Spaces

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. Choose **Docker** as the SDK
3. Upload all files from `server/` into the Space
4. In Space **Settings → Secrets**, add:
   - `ADMIN_KEY` = a secret string of your choice (e.g. `skindx-secret-2024`)
5. Wait for the Space to build and go green

6. Upload your initial model (one-time only):
```bash
curl -X POST "https://YOUR-SPACE.hf.space/model/upload" \
  -H "x-admin-key: skindx-secret-2024" \
  -F "file=@swin_skin.onnx"
```

7. Verify it's live:
```bash
curl https://YOUR-SPACE.hf.space/health
```

---

## Step 3 — Run the Windows Demo

```bash
cd demo
pip install -r requirements.txt

# Set your server URL
set SERVER_URL=https://YOUR-SPACE.hf.space   # Windows
# export SERVER_URL=https://YOUR-SPACE.hf.space  # Mac/Linux

python app.py
```

Browser opens at **http://localhost:7861**

Upload a skin image → get instant prediction → every 10 predictions,
weights are automatically sent to the server → server runs FedAvg →
global model improves.

---

## Step 4 — Use EdgeClient programmatically

```python
import os
os.environ["SERVER_URL"] = "https://YOUR-SPACE.hf.space"
os.environ["CLIENT_ID"]  = "my-device-01"

from edge_client.edge_client import EdgeClient

client = EdgeClient()
result = client.run_prediction("path/to/skin_image.jpg")

print(result["predicted_class"])   # e.g. "Eczema Photos"
print(result["confidence"])        # e.g. 87.3
print(result["top5"])              # list of top-5 with probabilities
```

---

## How the Federated Loop Works (Automatic)

```
Edge device makes prediction
         │
         ▼
  prediction_count += 1
         │
  count % 10 == 0?
    YES  │
         ▼
  POST /gradients/submit  ──────────►  Server receives weights
                                              │
                                              ▼
                                       run_aggregation() [background]
                                              │
                                       FedAvg(global, [client_update])
                                              │
                                       Save new swin_skin_v{N+1}.onnx
                                              │
         ◄─────────────────────────────  Edge polls /model/version
                                         every 5 min, downloads if newer
```

No admin action needed at any point.

---

## Environment Variables (Edge Client)

| Variable | Description | Default |
|----------|-------------|---------|
| `SERVER_URL` | HF Spaces URL | `https://your-space.hf.space` |
| `CLIENT_ID` | Unique device name | `edge-device-01` |
| `SUBMIT_EVERY` | Predictions before weight sync | `10` |
| `POLL_INTERVAL` | Seconds between model version checks | `300` |
| `MODEL_PATH` | Where local ONNX is stored | `./models/swin_skin.onnx` |

---

## Next Steps (After Demo Works)

- [ ] Add the **Domain Translator** (Raw face → Synthetic avatar) before the classifier
- [ ] Package `edge_client.py` as an **Android AAR** using ONNX Runtime for Android
- [ ] Add per-class confidence thresholds (flag low-confidence predictions)
- [ ] Add weighted FedAvg based on number of local samples per device
