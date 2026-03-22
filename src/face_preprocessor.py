"""
Crops and preprocesses detected face regions from frames.
Prepares clean 112x112 RGB face images for embedding generation.
Skips crops that are too small for reliable embedding.
"""

import cv2
import numpy as np
import logging
from src.config_loader import ConfigLoader

logger = logging.getLogger(__name__)

FACE_SIZE = (112, 112)
MIN_FACE_PIXELS = 20  # minimum width or height in pixels to attempt embedding


class FacePreprocessor:
    def __init__(self, config: ConfigLoader, padding: float = 0.2):
        self.padding = padding
        self.resize_w = config.get("video", "resize_width")
        self.resize_h = config.get("video", "resize_height")
        print(f"[FacePreprocessor] Initialized with padding={padding}, "
              f"min_face_pixels={MIN_FACE_PIXELS}")

    def crop(self, frame: np.ndarray, bbox: list) -> np.ndarray | None:
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]

        # Checking min face size before padding
        face_w = x2 - x1
        face_h = y2 - y1

        if face_w < MIN_FACE_PIXELS or face_h < MIN_FACE_PIXELS:
            logger.debug(f"Face too small ({face_w}x{face_h}) — skipping.")
            return None

        pad_x = int(face_w * self.padding)
        pad_y = int(face_h * self.padding)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)

        if x2 <= x1 or y2 <= y1:
            logger.warning(f"Invalid crop after clamping: {bbox}")
            return None

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_resized = cv2.resize(crop_rgb, FACE_SIZE)
        return crop_resized

    def crop_all(self, frame: np.ndarray, detections: list) -> list:
        results = []
        skipped = 0

        for det in detections:
            crop = self.crop(frame, det["bbox"])
            if crop is None:
                skipped += 1
                continue

            entry = dict(det)  # preserve track_id and all other keys
            entry["crop"] = crop
            results.append(entry)

        if skipped > 0:
            logger.debug(f"Skipped {skipped} too-small faces")

        return results