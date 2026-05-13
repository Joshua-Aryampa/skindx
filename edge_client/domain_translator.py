"""
edge_client/domain_translator.py
=================================
Domain Translator — Manual Lasso Mask + Skin Graft onto Avatar

Flow:
  1. Patient photo uploaded in Gradio UI
  2. OpenCV window opens — dermatologist draws lasso regions:
       - Face outline (outer boundary)
       - Left eye
       - Right eye
       - Mouth
  3. Dermatologist presses S to save mask
  4. Grafting runs automatically
  5. Avatar with patient skin returned to Gradio UI

Files required in same directory:
  - avatar_base.jpg
  - face_landmarker.task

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
MODEL_PATH  = str(_HERE / "face_landmarker.task")

# Avatar anchor points (left eye, right eye, mouth)
AVATAR_ANCHORS = np.array([
    [265, 284],
    [464, 283],
    [365, 410],
], dtype=np.float32)

# ── Instructions shown in the OpenCV window ───────────────────────────────────
INSTRUCTIONS = [
    "STEP 1: Click points around the FACE OUTLINE",
    "STEP 2: Press N for next region",
    "STEP 3: Click points around LEFT EYE",
    "STEP 4: Press N for next region",
    "STEP 5: Click points around RIGHT EYE",
    "STEP 6: Press N for next region",
    "STEP 7: Click points around MOUTH",
    "STEP 8: Press S to save and continue",
    "",
    "OTHER: Press Z to undo last point",
    "       Press R to restart current region",
]

REGION_NAMES  = ["Face Outline", "Left Eye", "Right Eye", "Mouth"]
REGION_COLORS = [
    (0, 255, 0),    # green  — face outline
    (255, 165, 0),  # orange — left eye
    (255, 165, 0),  # orange — right eye
    (0, 0, 255),    # red    — mouth
]


# ── Manual lasso tool ─────────────────────────────────────────────────────────

class LassoTool:
    """
    Interactive OpenCV lasso tool.
    Dermatologist clicks polygon points around each region.
    Press N to move to next region, S to save, Z to undo, R to restart.
    Returns a binary mask in the same dimensions as the input image.
    """

    def __init__(self, image: np.ndarray):
        self.image         = image.copy()
        self.display       = image.copy()
        self.h, self.w     = image.shape[:2]
        self.regions       = []          # list of completed polygons
        self.current_pts   = []          # points for current region
        self.region_idx    = 0           # which region we are on
        self.done          = False
        self.saved         = False

    def _redraw(self):
        """Redraw display from scratch."""
        self.display = self.image.copy()

        # Draw instruction panel on the right side
        panel_w = 380
        panel   = np.zeros((self.h, panel_w, 3), dtype=np.uint8)
        panel[:] = (30, 30, 30)

        # Title
        cv2.putText(panel, "MASKING TOOL", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)

        # Current region indicator
        if self.region_idx < len(REGION_NAMES):
            region_name = REGION_NAMES[self.region_idx]
            color       = REGION_COLORS[self.region_idx]
            cv2.putText(panel, f"Drawing: {region_name}", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # Instructions
        y = 110
        for line in INSTRUCTIONS:
            cv2.putText(panel, line, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (200, 200, 200), 1)
            y += 22

        # Completed regions indicator
        y += 15
        cv2.putText(panel, "Completed:", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        for i, name in enumerate(REGION_NAMES):
            y += 22
            done   = i < len(self.regions)
            color  = (0, 255, 0) if done else (100, 100, 100)
            status = "✓" if done else "○"
            cv2.putText(panel, f"  {status} {name}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

        # Combine image + panel
        combined = np.hstack([self.display, panel])

        # Draw completed regions on image side
        for i, pts in enumerate(self.regions):
            if len(pts) >= 3:
                color = REGION_COLORS[i]
                cv2.polylines(combined, [pts], True, color, 2)
                # Fill with semi-transparent overlay
                overlay = combined.copy()
                cv2.fillPoly(overlay, [pts], color)
                combined = cv2.addWeighted(combined, 0.85, overlay, 0.15, 0)

        # Draw current in-progress points
        color = REGION_COLORS[self.region_idx] if self.region_idx < 4 else (255, 255, 255)
        for pt in self.current_pts:
            cv2.circle(combined, pt, 4, color, -1)
        if len(self.current_pts) >= 2:
            cv2.polylines(combined, [np.array(self.current_pts)], False, color, 1)

        # Point count
        cv2.putText(combined,
                    f"Points: {len(self.current_pts)}",
                    (self.w + 10, self.h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        return combined

    def _mouse_callback(self, event, x, y, flags, param):
        # Only accept clicks on the image side (not the panel)
        if x >= self.w:
            return
        if event == cv2.EVENT_LBUTTONDOWN and self.region_idx < 4:
            self.current_pts.append((x, y))

    def run(self):
        """
        Open the interactive window and wait for the dermatologist to
        complete all regions and press S.
        Returns a binary mask (np.ndarray, same size as input image).
        """
        win = "SkinDx — Draw mask regions (see instructions on right)"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, self._mouse_callback)

        while True:
            frame = self._redraw()
            cv2.imshow(win, frame)
            key   = cv2.waitKey(20) & 0xFF

            # N — finish current region, move to next
            if key == ord('n') or key == ord('N'):
                if len(self.current_pts) >= 3 and self.region_idx < 4:
                    self.regions.append(np.array(self.current_pts, dtype=np.int32))
                    self.current_pts = []
                    self.region_idx += 1
                    log.info(f"Region {self.region_idx} saved, moving to next")
                else:
                    log.warning("Need at least 3 points to complete a region")

            # S — save and finish (only if all 4 regions done)
            elif key == ord('s') or key == ord('S'):
                if len(self.regions) == 4:
                    self.saved = True
                    break
                elif len(self.current_pts) >= 3 and self.region_idx < 4:
                    # Auto-complete current region then save
                    self.regions.append(np.array(self.current_pts, dtype=np.int32))
                    self.region_idx += 1
                    if len(self.regions) == 4:
                        self.saved = True
                        break
                else:
                    # Show warning on frame
                    remaining = 4 - len(self.regions)
                    log.warning(f"Complete all 4 regions first. {remaining} remaining.")

            # Z — undo last point
            elif key == ord('z') or key == ord('Z'):
                if self.current_pts:
                    self.current_pts.pop()

            # R — restart current region
            elif key == ord('r') or key == ord('R'):
                self.current_pts = []

            # ESC — cancel
            elif key == 27:
                break

        cv2.destroyAllWindows()

        if not self.saved or len(self.regions) < 4:
            return None

        return self._build_mask()

    def _build_mask(self) -> np.ndarray:
        """
        Build binary mask from the 4 drawn regions.
        Face outline = white (skin to graft)
        Eyes + mouth = black (cut out — avatar features show through)
        """
        mask = np.zeros((self.h, self.w), dtype=np.uint8)

        # Fill face outline white
        cv2.fillPoly(mask, [self.regions[0]], 255)

        # Cut out eyes and mouth (fill black)
        cv2.fillPoly(mask, [self.regions[1]], 0)   # left eye
        cv2.fillPoly(mask, [self.regions[2]], 0)   # right eye
        cv2.fillPoly(mask, [self.regions[3]], 0)   # mouth

        return mask


# ── Main translator ───────────────────────────────────────────────────────────

class DomainTranslator:

    def __init__(self):
        self.available = False
        self.avatar    = None

        for path, name in [
            (AVATAR_PATH, "avatar_base.jpg"),
            (MODEL_PATH,  "face_landmarker.task"),
        ]:
            if not Path(path).exists():
                log.warning(f"Missing asset: {name} — translator disabled")
                return

        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            base_options  = python.BaseOptions(model_asset_path=MODEL_PATH)
            options       = vision.FaceLandmarkerOptions(
                base_options=base_options, num_faces=1
            )
            self.detector  = vision.FaceLandmarker.create_from_options(options)
            self.avatar    = cv2.imread(AVATAR_PATH)
            self.available = True
            log.info("DomainTranslator initialised (manual lasso graft)")

        except Exception as e:
            log.warning(f"DomainTranslator init failed ({e}) — disabled")

    # ── Landmark detection ────────────────────────────────────────────────────

    def _get_landmarks(self, image_path: str):
        import mediapipe as mp
        mp_image = mp.Image.create_from_file(image_path)
        result   = self.detector.detect(mp_image)
        if not result.face_landmarks:
            return None
        lm   = result.face_landmarks[0]
        w, h = mp_image.width, mp_image.height
        return np.array([
            [lm[33].x  * w, lm[33].y  * h],
            [lm[263].x * w, lm[263].y * h],
            [lm[13].x  * w, lm[13].y  * h],
        ], dtype=np.float32)

    # ── Graft ─────────────────────────────────────────────────────────────────

    def _graft(self, patient: np.ndarray, patient_path: str,
               mask: np.ndarray) -> np.ndarray:
        avatar     = self.avatar.copy()
        h_av, w_av = avatar.shape[:2]
        h_p,  w_p  = patient.shape[:2]

        # Detect landmarks
        patient_anchors = self._get_landmarks(patient_path)
        if patient_anchors is None:
            return None

        # Pad patient + mask
        pad = max(h_av, w_av)
        patient_padded = cv2.copyMakeBorder(
            patient, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0
        )
        mask_padded = cv2.copyMakeBorder(
            mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0
        )
        patient_anchors_padded = patient_anchors + np.array([pad, pad], dtype=np.float32)

        # Scale to match avatar face width
        avatar_face_w  = np.linalg.norm(AVATAR_ANCHORS[1] - AVATAR_ANCHORS[0])
        patient_face_w = np.linalg.norm(patient_anchors[1] - patient_anchors[0])
        if patient_face_w < 1:
            return None

        scale        = avatar_face_w / patient_face_w
        face_centre  = patient_anchors_padded.mean(axis=0)
        scale_matrix = cv2.getRotationMatrix2D(
            (float(face_centre[0]), float(face_centre[1])), 0, scale
        )
        h_pad, w_pad   = patient_padded.shape[:2]
        patient_scaled = cv2.warpAffine(patient_padded, scale_matrix, (w_pad, h_pad))
        mask_scaled    = cv2.warpAffine(mask_padded,    scale_matrix, (w_pad, h_pad))

        # Update anchors after scale
        ones                   = np.ones((3, 1), dtype=np.float32)
        anchors_h              = np.hstack([patient_anchors_padded, ones])
        patient_anchors_scaled = (scale_matrix @ anchors_h.T).T

        # Affine warp to avatar space
        warp_matrix = cv2.getAffineTransform(
            patient_anchors_scaled.astype(np.float32), AVATAR_ANCHORS
        )
        warped_skin = cv2.warpAffine(patient_scaled, warp_matrix, (w_av, h_av))
        warped_mask = cv2.warpAffine(mask_scaled,    warp_matrix, (w_av, h_av))

        # Feathered blend
        alpha  = cv2.GaussianBlur(warped_mask.astype(np.float32) / 255.0, (21, 21), 0)

        # Only blend where patient content exists
        skin_gray    = cv2.cvtColor(warped_skin, cv2.COLOR_BGR2GRAY)
        has_content  = cv2.GaussianBlur((skin_gray > 0).astype(np.float32), (21, 21), 0)

        final_alpha  = alpha * has_content
        final_alpha3 = cv2.merge([final_alpha, final_alpha, final_alpha])

        result = (warped_skin.astype(np.float32) * final_alpha3 +
                  avatar.astype(np.float32)      * (1.0 - final_alpha3))

        return result.astype(np.uint8)

    # ── Public API ────────────────────────────────────────────────────────────

    def translate(self, image_path: str) -> str:
        """
        Opens lasso tool for dermatologist to draw mask,
        then grafts patient skin onto avatar.
        Returns path to grafted image, or original if cancelled/no face.
        """
        if not self.available:
            log.info("Translator unavailable — passing image through")
            return image_path

        patient = cv2.imread(image_path)
        if patient is None:
            return image_path

        # Open lasso tool
        log.info("Opening lasso masking tool...")
        tool = LassoTool(patient)
        mask = tool.run()

        if mask is None:
            log.info("Masking cancelled — passing image through")
            return image_path

        # Graft
        try:
            result = self._graft(patient, image_path, mask)
        except Exception as e:
            log.warning(f"Graft failed ({e}) — passing image through")
            return image_path

        if result is None:
            log.info("No face landmarks detected — passing image through")
            return image_path

        stem     = Path(image_path).stem
        out_path = str(TRANSLATED_DIR / f"{stem}_avatar.jpg")
        cv2.imwrite(out_path, result)
        log.info(f"Grafted image saved → {out_path}")
        return out_path

    def translate_pil(self, pil_image: Image.Image) -> Image.Image:
        """Translate a PIL Image and return a PIL Image."""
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
