"""
Returns bounding boxes and confidence scores for all detected faces in a frame.
"""

import logging
import numpy as np
from ultralytics import YOLO
from src.config_loader import ConfigLoader

logger = logging.getLogger(__name__)


class FaceDetector:
    def __init__(self, config: ConfigLoader):
        model_path = config.get("detection", "model_path")
        self.conf_threshold = config.get("detection", "confidence_threshold")
        self.iou_threshold = config.get("detection", "iou_threshold")

        logger.info(f"Loading YOLO model from: {model_path}")
        self.model = YOLO(model_path)
        print(f"[FaceDetector] Model loaded: {model_path}")

    def detect(self, frame: np.ndarray) -> list[dict]:
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )

        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])

                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": round(conf, 3)
                })

        logger.debug(f"Detected {len(detections)} face(s)")
        return detections