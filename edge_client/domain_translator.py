"""
edge_client/domain_translator.py
=================================
Domain Translator — Skin Graft onto Fixed Avatar

Pipeline:
  1. Detect 3 face landmarks on patient photo
  2. Scale patient image to match avatar face width
  3. Affine warp patient skin to align with avatar anchor points
  4. Apply pre-drawn surgical mask (already in avatar coordinate space)
  5. Blend: avatar face shape + patient skin texture + lesions
  6. If no face detected → pass image through unchanged

Files required in same directory as this script:
  - avatar_base.jpg       (fixed base avatar)
  - surgical_mask.png     (mask drawn on avatar, NOT on patient)
  - face_landmarker.task  (MediaPipe model)

Requirements:
    pip install mediapipe opencv-python
"""

import logging
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

TRANSLATED_DIR = Path(os.getenv("TRANSLATED_DIR", "./translated"))
TRANSLATED_DIR.mkdir(parents=True, exist_ok=True)

_HERE       = Path(__file__).parent
AVATAR_PATH = str(_HERE / "avatar_base.jpg")
MASK_PATH   = str(_HERE / "surgical_mask.png")
MODEL_PATH  = str(_HERE / "face_landmarker.task")

# Fixed anchor points on avatar_base.jpg
# (left eye, right eye, mouth centre)
AVATAR_ANCHORS = np.array([
    [267, 284],
    [464, 284],
    [367, 412],
], dtype=np.float32)


class DomainTranslator:

    def __init__(self):
        self.available = False
        self.avatar    = None
        self.mask      = None

        for path, name in [
            (AVATAR_PATH, "avatar_base.jpg"),
            (MASK_PATH,   "surgical_mask.png"),
            (MODEL_PATH,  "face_landmarker.task"),
        ]:
            if not Path(path).exists():
                log.warning(f"Missing asset: {name} — translator disabled")
                return

        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            base_options   = python.BaseOptions(model_asset_path=MODEL_PATH)
            options        = vision.FaceLandmarkerOptions(
                base_options=base_options, num_faces=1
            )
            self.detector  = vision.FaceLandmarker.create_from_options(options)

            # Load avatar and mask once — resize mask to avatar dimensions
            self.avatar = cv2.imread(AVATAR_PATH)
            h_av, w_av  = self.avatar.shape[:2]

            mask_raw    = cv2.imread(MASK_PATH, cv2.IMREAD_UNCHANGED)
            if mask_raw.ndim == 2:
                mask_gray = mask_raw
            elif mask_raw.shape[2] == 4:
                mask_gray = mask_raw[:, :, 3]
            else:
                mask_gray = cv2.cvtColor(mask_raw, cv2.COLOR_BGR2GRAY)

            # Resize mask to exactly match avatar dimensions
            self.mask      = cv2.resize(mask_gray, (w_av, h_av),
                                        interpolation=cv2.INTER_NEAREST)
            self.available = True
            log.info("DomainTranslator initialised (skin graft pipeline)")

        except Exception as e:
            log.warning(f"DomainTranslator init failed ({e}) — disabled")

    # ── Landmark detection ────────────────────────────────────────────────────

    def _get_landmarks(self, image_path: str):
        import mediapipe as mp
        mp_image  = mp.Image.create_from_file(image_path)
        result    = self.detector.detect(mp_image)
        if not result.face_landmarks:
            return None
        lm = result.face_landmarks[0]
        w, h = mp_image.width, mp_image.height
        return np.array([
            [lm[33].x  * w, lm[33].y  * h],   # left eye
            [lm[263].x * w, lm[263].y * h],   # right eye
            [lm[13].x  * w, lm[13].y  * h],   # mouth
        ], dtype=np.float32)

    # ── Graft pipeline ────────────────────────────────────────────────────────

    def _graft(self, patient_path: str) -> np.ndarray:
        avatar   = self.avatar.copy()
        h_av, w_av = avatar.shape[:2]

        patient  = cv2.imread(patient_path)
        h_p, w_p = patient.shape[:2]

        # Detect patient landmarks
        patient_anchors = self._get_landmarks(patient_path)
        if patient_anchors is None:
            return None

        # Scale patient image so face width matches avatar face width
        avatar_face_w  = np.linalg.norm(AVATAR_ANCHORS[1] - AVATAR_ANCHORS[0])
        patient_face_w = np.linalg.norm(patient_anchors[1] - patient_anchors[0])
        if patient_face_w < 1:
            return None

        scale          = avatar_face_w / patient_face_w
        patient_centre = patient_anchors.mean(axis=0)
        scale_matrix   = cv2.getRotationMatrix2D(
            (float(patient_centre[0]), float(patient_centre[1])), 0, scale
        )
        patient_scaled = cv2.warpAffine(patient, scale_matrix, (w_p, h_p))

        # Transform landmarks to scaled patient space
        ones                   = np.ones((3, 1), dtype=np.float32)
        anchors_h              = np.hstack([patient_anchors, ones])
        patient_anchors_scaled = (scale_matrix @ anchors_h.T).T

        # Affine warp: align scaled patient anchors → avatar anchors
        warp_matrix  = cv2.getAffineTransform(
            patient_anchors_scaled.astype(np.float32), AVATAR_ANCHORS
        )
        warped_skin  = cv2.warpAffine(patient_scaled, warp_matrix, (w_av, h_av))

        # ── KEY FIX ──────────────────────────────────────────────────────────
        # Use mask directly in avatar space — DO NOT warp the mask.
        # The mask was drawn on the avatar, so it already lines up perfectly
        # regardless of which patient image is uploaded.
        # ─────────────────────────────────────────────────────────────────────
        mask = self.mask   # already resized to (h_av, w_av)

        # Feathered blend using the fixed avatar-space mask
        alpha  = cv2.GaussianBlur(mask.astype(float) / 255.0, (21, 21), 0)
        alpha3 = cv2.merge([alpha, alpha, alpha])

        result = (warped_skin.astype(float) * alpha3 +
                  avatar.astype(float)      * (1.0 - alpha3))

        return result.astype(np.uint8)

    # ── Public API ────────────────────────────────────────────────────────────

    def translate(self, image_path: str) -> str:
        if not self.available:
            log.info("Translator unavailable — passing image through")
            return image_path

        try:
            result = self._graft(image_path)
        except Exception as e:
            log.warning(f"Graft failed ({e}) — passing image through")
            return image_path

        if result is None:
            log.info("No face detected — image passed through unchanged")
            return image_path

        stem     = Path(image_path).stem
        out_path = str(TRANSLATED_DIR / f"{stem}_avatar.jpg")
        cv2.imwrite(out_path, result)
        log.info(f"Grafted image saved → {out_path}")
        return out_path

    def translate_pil(self, pil_image: Image.Image) -> Image.Image:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            pil_image.save(tmp.name)
            tmp_path = tmp.name
        try:
            out_path = self.translate(tmp_path)
            out_bgr  = cv2.imread(out_path)
            out_rgb  = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
            return Image.fromarray(out_rgb)
        finally:
            os.unlink(tmp_path)


# ── CLI test ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python domain_translator.py <patient_image_path>")
        sys.exit(1)

    logging.basicConfig(level=logging.INFO)
    dt     = DomainTranslator()
    result = dt.translate(sys.argv[1])
    print(f"Saved: {result}")

    original = cv2.imread(sys.argv[1])
    grafted  = cv2.imread(result)
    original = cv2.resize(original, (grafted.shape[1], grafted.shape[0]))
    combined = np.hstack([original, grafted])
    cv2.imshow("Original  |  Grafted Avatar", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
