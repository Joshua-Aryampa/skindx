"""
model_export/export_to_torchscript.py
======================================
Converts swin_dynamic_int8.pth → swin_skin.ptl (TorchScript Lite)

Fully preserves dynamic INT8 quantization — no dequantization.

Usage:
    python export_to_torchscript.py --weights swin_dynamic_int8.pth --out swin_skin.ptl

Requirements:
    pip install timm torch
"""

import argparse
import copy
import os

import torch
import torch.quantization
import timm

NUM_CLASSES = 23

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


def load_quantized_model(weights_path: str) -> torch.nn.Module:
    print(f"[1/4] Rebuilding swin_tiny_patch4_window7_224  ({NUM_CLASSES} classes)")
    base = timm.create_model(
        "swin_tiny_patch4_window7_224", pretrained=False, num_classes=NUM_CLASSES
    )
    base.eval()

    print("[2/4] Applying dynamic INT8 quantisation (Linear layers)")
    quantized = torch.quantization.quantize_dynamic(
        copy.deepcopy(base), {torch.nn.Linear}, dtype=torch.qint8
    )
    quantized.eval()

    print(f"[3/4] Loading weights: {weights_path}")
    state = torch.load(weights_path, map_location="cpu")
    quantized.load_state_dict(state)
    quantized.eval()
    print("      Weights loaded ✓")
    return quantized


def export_torchscript(model: torch.nn.Module, out_path: str):
    print(f"[4/4] Tracing and exporting to TorchScript → {out_path}")
    dummy = torch.randn(1, 3, 224, 224)

    with torch.no_grad():
        traced = torch.jit.trace(model, dummy)

    # Save as TorchScript Lite (works on Android + desktop)
    traced._save_for_lite_interpreter(out_path)

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"      Saved — {size_mb:.1f} MB ✓")
    return traced


def verify(traced, out_path: str):
    print("\n[Verify] Loading and running sanity check...")
    loaded = torch.jit.load(out_path)
    loaded.eval()

    dummy = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = loaded(dummy)

    assert out.shape == (1, NUM_CLASSES), f"Unexpected shape: {out.shape}"
    pred = int(out.argmax(dim=1).item())
    print(f"      Output shape : {out.shape}  ✓")
    print(f"      Sample pred  : [{pred}] {CLASS_NAMES[pred]}")
    print("      Verified ✓\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="swin_dynamic_int8.pth")
    parser.add_argument("--out",     default="swin_skin.ptl")
    args = parser.parse_args()

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    model  = load_quantized_model(args.weights)
    traced = export_torchscript(model, args.out)
    verify(traced, args.out)

    print("=" * 50)
    print(f"  Done: {args.out}")
    print(f"  Format: TorchScript Lite (.ptl)")
    print(f"  Quantization: dynamic INT8 preserved ✓")
    print("=" * 50)


if __name__ == "__main__":
    main()
