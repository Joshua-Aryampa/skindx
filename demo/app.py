"""
demo/app.py
===========
SkinDx Windows Demo — Gradio Web UI (Dermatologist View)
- Top-3 predictions
- Dermatologist clicks Confirm (agrees) or Correct (picks right diagnosis)

Usage:
    python app.py

Requirements:
    pip install gradio Pillow numpy requests timm torch plotly
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "edge_client"))

import gradio as gr
import numpy as np
import requests
from PIL import Image

from edge_client import EdgeClient, CLASS_NAMES, SERVER_URL, CLIENT_ID

print("Initialising SkinDx Edge Client...")
client = EdgeClient()
print("Ready.\n")

last_result = {}


# ── Image Pre-processing ───────────────────────────────────────────────────

def process_on_upload(image):
    """Triggered immediately when a file is selected. Grafts skin onto avatar."""
    if image is None:
        return None
    try:
        # Use the translator to create the privacy avatar
        # If the input is a path (filepath), translate it; if PIL, use translate_pil
        if isinstance(image, str):
            return client.translator.translate(image)
        else:
            return client.translator.translate_pil(image)
    except Exception as e:
        print(f"Grafting failed: {e}")
        return image


# ── Feedback helpers ───────────────────────────────────────────────────────

def _save_and_send(payload: dict) -> str:
    feedback_log = Path(__file__).parent / "feedback_log.json"
    existing = []
    if feedback_log.exists():
        with open(feedback_log) as f:
            existing = json.load(f)
    existing.append(payload)
    with open(feedback_log, "w") as f:
        json.dump(existing, f, indent=2)

    try:
        r = requests.post(f"{SERVER_URL}/feedback/submit", json=payload, timeout=10)
        server_msg = "Sent to server ✓" if r.ok else "Saved locally (server unreachable)"
    except Exception:
        server_msg = "Saved locally (server unreachable)"
    return server_msg


def on_confirm():
    """Dermatologist agrees with the top prediction — reset UI after."""
    if not last_result:
        return (gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), "⚠️ No prediction to confirm yet.")
    payload = {
        "client_id":        CLIENT_ID,
        "image_path":       last_result.get("image_path", ""),
        "model_prediction": last_result.get("predicted_class", ""),
        "confirmed_class":  last_result.get("predicted_class", ""),
        "confidence":       last_result.get("confidence", 0),
        "action":           "confirmed",
    }
    _save_and_send(payload)
    return (
        None,                                                    # clear image upload
        "*Upload an image and click Analyse.*",                  # reset result text
        None,                                                    # clear chart
        gr.update(visible=False),                                # hide derm panel
        gr.update(visible=False),                                # hide correction row
        gr.update(visible=False),                                # hide submit btn
        "",                                                      # clear feedback text
    )


def on_correct_clicked():
    """Show the correction dropdown when dermatologist clicks Correct."""
    return (
        gr.update(visible=True),    # show dropdown
        gr.update(visible=True),    # show submit button
        "",                         # clear feedback text
    )


def on_submit_correction(corrected_class: str):
    """Dermatologist submits correction — reset UI after."""
    if not last_result:
        return (gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), "⚠️ No prediction to correct yet.")
    if corrected_class == last_result.get("predicted_class", ""):
        return (gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(),
                "ℹ️ Same as model prediction — use Confirm instead.")
    payload = {
        "client_id":        CLIENT_ID,
        "image_path":       last_result.get("image_path", ""),
        "model_prediction": last_result.get("predicted_class", ""),
        "confirmed_class":  corrected_class,
        "confidence":       last_result.get("confidence", 0),
        "action":           "corrected",
    }
    _save_and_send(payload)
    return (
        None,                                                    # clear image upload
        "*Upload an image and click Analyse.*",                  # reset result text
        None,                                                    # clear chart
        gr.update(visible=False),                                # hide derm panel
        gr.update(visible=False),                                # hide correction row
        gr.update(visible=False),                                # hide submit btn
        "",                                                      # clear feedback text
    )


# ── Inference ──────────────────────────────────────────────────────────────

def run_inference(image_path):
    global last_result

    if image_path is None:
        return (
            "*Upload an image and click Analyse.*",
            None,
            gr.update(visible=False),   # derm panel
            gr.update(visible=False),   # correction row
            gr.update(visible=False),   # submit btn
            "",                         # feedback text
        )

    # Note: image_path here is already the path to the avatar because of the .upload event
    result = client.run_prediction(image_path)
    last_result = result

    pred_class = result["predicted_class"]
    confidence = result["confidence"]
    pred_num   = result["prediction_number"]
    next_sync  = 10 - (pred_num % 10) if pred_num % 10 != 0 else 10
    top3       = result["top5"][:3]

    # ── Result text ────────────────────────────────────────────────────────
    result_text = f"### 🔬 Diagnosis Result\n\n"
    result_text += f"**Predicted Condition:** {pred_class}\n\n"
    result_text += f"**Confidence:** {confidence:.1f}%\n\n---\n#### Top 3 Predictions\n\n"

    for i, t in enumerate(top3, 1):
        bar_len = int(t["probability"] / 2)
        bar = "█" * bar_len + "░" * (50 - bar_len)
        result_text += f"**{i}. {t['class'][:50]}**\n`{bar}` {t['probability']:.1f}%\n\n"

    result_text += f"---\n*Prediction #{pred_num} · {next_sync} more until next weight sync*"

    # ── Chart ──────────────────────────────────────────────────────────────
    names  = [t["class"][:38] + "…" if len(t["class"]) > 38 else t["class"] for t in top3]
    probs  = [t["probability"] for t in top3]

    import plotly.graph_objects as go
    fig = go.Figure(go.Bar(
        x=probs, y=names, orientation="h",
        marker_color=["#2ecc71", "#3498db", "#9b59b6"],
        text=[f"{p:.1f}%" for p in probs],
        textposition="outside",
    ))
    fig.update_layout(
        title="Top-3 Prediction Confidence",
        xaxis=dict(title="Confidence (%)", range=[0, 115]),
        height=200,
        margin=dict(l=10, r=60, t=40, b=30),
        plot_bgcolor="#0f1117",
        paper_bgcolor="#0f1117",
        font=dict(color="#e0e0e0"),
    )
    fig.update_yaxes(autorange="reversed")

    return (
        result_text,
        fig,
        gr.update(visible=True),    # show derm panel
        gr.update(visible=False),   # hide correction row
        gr.update(visible=False),   # hide submit button
        "",                         # clear old feedback
    )


# ── UI ─────────────────────────────────────────────────────────────────────

with gr.Blocks(title="SkinDx — Dermatologist View") as demo:

    gr.HTML("""
        <div style="text-align:center;padding:1rem 0 0.2rem;">
            <h1 style="font-size:1.8rem;font-weight:700;color:#2ecc71;margin:0;">🧬 SkinDx</h1>
            <p style="color:#aaa;margin:4px 0 0;font-size:0.85rem;">
                Dermatologist View · On-Device Federated Classifier
            </p>
        </div>
    """)

    with gr.Row(equal_height=False):

        # ── Left: upload ───────────────────────────────────────────────
        with gr.Column(scale=1, min_width=300):
            image_input = gr.Image(type="filepath", label="Upload Skin Image", height=280)
            submit_btn  = gr.Button("🔍 Analyse", variant="primary", size="lg")
            
            gr.HTML("""
                <div style="background:#1e2533;border-radius:8px;padding:10px 12px;
                            margin-top:8px;font-size:0.78rem;color:#aaa;line-height:1.8;">
                    <b style="color:#2ecc71;">How it works</b><br>
                    1. Upload a skin lesion photo<br>
                    2. Model runs <b>locally</b> on this device<br>
                    3. Confirm or correct the prediction below<br>
                    4. Every <b>10 predictions</b>, weights sync to cloud<br>
                    5. Global model improves over time
                </div>
            """)

        # ── Right: results ─────────────────────────────────────────────
        with gr.Column(scale=2, min_width=400):

            result_md  = gr.Markdown("*Upload an image and click Analyse.*")
            chart_plot = gr.Plot(label="Confidence Chart")

            # Dermatologist panel — hidden until prediction made
            with gr.Group(visible=False) as derm_panel:
                gr.HTML("""
                    <div style="border-top:1px solid #2ecc7155;margin:8px 0 10px;
                                padding-top:10px;">
                        <span style="color:#2ecc71;font-weight:700;font-size:0.88rem;">
                            🩺 Dermatologist Review
                        </span>
                        <span style="color:#aaa;font-size:0.75rem;margin-left:8px;">
                            Is the prediction correct?
                        </span>
                    </div>
                """)

                # Confirm / Correct buttons always visible in panel
                with gr.Row():
                    confirm_btn = gr.Button("✅ Confirm", variant="primary", size="sm")
                    correct_btn = gr.Button("✏️ Correct", variant="secondary", size="sm")

                # Correction row — hidden until Correct is clicked
                with gr.Row(visible=False) as correction_row:
                    corrected_class = gr.Dropdown(
                        choices=CLASS_NAMES,
                        label="Select correct diagnosis",
                        value=CLASS_NAMES[0],
                        scale=3,
                    )
                    submit_correction_btn = gr.Button(
                        "Submit", variant="primary", size="sm", scale=1
                    )

                feedback_output = gr.Markdown("")

    gr.HTML("""
        <div style="text-align:center;color:#444;font-size:0.7rem;padding:0.6rem 0;">
            ⚠️ For research and demonstration purposes only. Not a medical diagnostic tool.
        </div>
    """)

    # ── Events ─────────────────────────────────────────────────────────────

    # 1. Functional Change: Automatically graft on upload
    image_input.upload(
        fn=process_on_upload,
        inputs=[image_input],
        outputs=[image_input]
    )

    submit_btn.click(
        fn=run_inference,
        inputs=[image_input],
        outputs=[result_md, chart_plot, derm_panel,
                 correction_row, submit_correction_btn, feedback_output],
    )

    confirm_btn.click(
        fn=on_confirm,
        inputs=[],
        outputs=[image_input, result_md, chart_plot,
                 derm_panel, correction_row, submit_correction_btn, feedback_output],
    )

    correct_btn.click(
        fn=on_correct_clicked,
        inputs=[],
        outputs=[correction_row, submit_correction_btn, feedback_output],
    )

    submit_correction_btn.click(
        fn=on_submit_correction,
        inputs=[corrected_class],
        outputs=[image_input, result_md, chart_plot,
                 derm_panel, correction_row, submit_correction_btn, feedback_output],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False,
        inbrowser=True,
        theme=gr.themes.Base(primary_hue="emerald", neutral_hue="slate"),
    )