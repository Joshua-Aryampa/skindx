"""
edge_client/domain_translator.py
=================================
Automated Domain Translator — MediaPipe Mesh Mask + Skin Grafting

Flow:
  1. Patient photo uploaded.
  2. MediaPipe detects 478 face landmarks.
  3. Automated mask created for skin (Face silhouette minus eyes/mouth).
  4. Patient skin is warped and grafted onto avatar_base.jpg.
  5. Resulting image preserves skin texture but removes patient identity.
"""

import logging
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

log = logging.getLogger(__name__)

TRANSLATED_DIR = Path(os.getenv("TRANSLATED_DIR", "./translated"))
TRANSLATED_DIR.mkdir(parents=True, exist_ok=True)

_HERE       = Path(__file__).parent
AVATAR_PATH = str(_HERE / "avatar_base.jpg")
MODEL_PATH  = str(_HERE / "face_landmarker.task")

# MediaPipe Mesh Indices
SILHOUETTE = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
L_EYE      = [33, 160, 158, 133, 153, 144]
R_EYE      = [362, 385, 387, 263, 373, 380]
MOUTH      = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88]

# Key points for Affine Alignment (Left pupil, Right pupil, Mouth center)
ALIGN_POINTS = [468, 473, 13] 

class DomainTranslator:
    def __init__(self):
        self.available = False
        if not os.path.exists(MODEL_PATH):
            log.error(f"Face landmarker model not found at {MODEL_PATH}")
            return
        
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        # Fix: Removed the problematic 'output_face_transformation_matrixes' argument
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        
        # Pre-process Avatar base
        if not os.path.exists(AVATAR_PATH):
            log.error(f"Avatar base not found at {AVATAR_PATH}")
            return

        self.avatar_img = cv2.imread(AVATAR_PATH)
        self.avatar_landmarks = self._get_landmarks_from_path(AVATAR_PATH)
        
        if self.avatar_landmarks is None:
            log.error("Could not detect landmarks on Avatar base.")
            return

        self.available = True
        log.info("DomainTranslator initialized with automated mesh masking.")

    def _get_landmarks_from_path(self, path: str):
        mp_image = mp.Image.create_from_file(path)
        res = self.detector.detect(mp_image)
        if not res.face_landmarks:
            return None
        
        h, w = mp_image.height, mp_image.width
        return np.array([[l.x * w, l.y * h] for l in res.face_landmarks[0]], dtype=np.float32)

    def _create_mask(self, landmarks, shape):
        h, w = shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        def to_pts(indices):
            return landmarks[indices].astype(np.int32)

        # Draw face silhouette
        cv2.fillPoly(mask, [to_pts(SILHOUETTE)], 255)
        # Punch holes for eyes and mouth
        cv2.fillPoly(mask, [to_pts(L_EYE)], 0)
        cv2.fillPoly(mask, [to_pts(R_EYE)], 0)
        cv2.fillPoly(mask, [to_pts(MOUTH)], 0)
        
        # Soften edges slightly for better blending
        mask = cv2.GaussianBlur(mask, (21, 21), 0)
        return mask

    def _graft(self, patient_img, patient_lms):
        src_pts = patient_lms[ALIGN_POINTS]
        dst_pts = self.avatar_landmarks[ALIGN_POINTS]

        # Calculate Affine Transform based on eyes and mouth
        M = cv2.getAffineTransform(src_pts, dst_pts)
        
        h_av, w_av = self.avatar_img.shape[:2]
        warped_patient = cv2.warpAffine(patient_img, M, (w_av, h_av))
        
        patient_mask = self._create_mask(patient_lms, patient_img.shape)
        warped_mask  = cv2.warpAffine(patient_mask, M, (w_av, h_av))
        
        # Blend the skin texture
        mask_3ch = cv2.merge([warped_mask, warped_mask, warped_mask]).astype(float) / 255.0
        
        grafted = (warped_patient.astype(float) * mask_3ch + 
                   self.avatar_img.astype(float) * (1.0 - mask_3ch))
        
        return grafted.astype(np.uint8)

    def translate(self, image_path: str) -> str:
        if not self.available:
            log.warning("Translator unavailable, returning original.")
            return image_path

        patient_img = cv2.imread(image_path)
        if patient_img is None:
            return image_path

        log.info(f"Processing: {image_path}")
        patient_lms = self._get_landmarks_from_path(image_path)
        
        if patient_lms is None:
            log.warning("No face detected in patient photo.")
            return image_path

        try:
            result_img = self._graft(patient_img, patient_lms)
            
            stem = Path(image_path).stem
            out_path = str(TRANSLATED_DIR / f"{stem}_avatar.jpg")
            cv2.imwrite(out_path, result_img)
            log.info(f"Grafted image saved → {out_path}")
            return out_path
            
        except Exception as e:
            log.error(f"Grafting failed: {e}")
            return image_path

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
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    if len(sys.argv) < 2:
        print("Usage: python domain_translator.py <image_path>")
    else:
        dt = DomainTranslator()
        if dt.available:
            res = dt.translate(sys.argv[1])
            print(f"Result: {res}")
        else:
            print("Translator initialization failed. Check logs.")