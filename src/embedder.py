"""
Generates ArcFace embeddings using InsightFace recognition model directly.
Bypasses internal detector to avoid landmark shape mismatch errors.
"""
import cv2
import numpy as np
import logging
import onnxruntime as ort
import os
from src.config_loader import ConfigLoader

logger = logging.getLogger(__name__)


class FaceEmbedder:
    def __init__(self, config: ConfigLoader):
        """
        Loads ArcFace recognition ONNX model directly.
        Bypasses FaceAnalysis to avoid internal detection conflicts.
        """
        self.similarity_threshold = config.get("embedding", "similarity_threshold")

        # Path where insightface downloads buffalo_sc
        model_path = os.path.join(
            os.path.expanduser("~"),
            ".insightface", "models", "buffalo_sc", "w600k_mbf.onnx"
        )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"ArcFace model not found at {model_path}. "
                "Run: python -c \"from insightface.app import FaceAnalysis; "
                "app=FaceAnalysis(name='buffalo_sc'); app.prepare(ctx_id=0)\""
            )

        print(f"[FaceEmbedder] Loading ArcFace ONNX directly: {model_path}")
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        print(f"[FaceEmbedder] Ready. Threshold: {self.similarity_threshold}")

    def _preprocess(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Prepares face crop for ArcFace ONNX input.
        Input: RGB (112,112,3) → Output: float32 (1,3,112,112) normalized
        """
        # Resize to exactly 112x112
        img = cv2.resize(face_crop, (112, 112))

        # Convert RGB to BGR for model
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # Normalize to [-1, 1]
        img = img.astype(np.float32)
        img = (img - 127.5) / 127.5

        # HWC → CHW → NCHW
        img = img.transpose(2, 0, 1)
        img = np.expand_dims(img, axis=0)

        return img

    def get_embedding(self, face_crop: np.ndarray) -> np.ndarray | None:
        """
        Generates normalized ArcFace embedding from 112x112 RGB face crop.
        Args:
            face_crop: RGB numpy array (112, 112, 3)
        Returns:
            L2-normalized 512-dim embedding or None if failed
        """
        try:
            inp = self._preprocess(face_crop)
            outputs = self.session.run(None, {self.input_name: inp})
            embedding = outputs[0][0]

            # L2 normalize
            norm = np.linalg.norm(embedding)
            if norm == 0:
                return None
            embedding = embedding / norm

            return embedding.astype(np.float32)

        except Exception as e:
            logger.warning(f"Embedding failed: {e}")
            return None

    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        return float(np.dot(emb1, emb2))

    def is_same_person(self, emb1: np.ndarray, emb2: np.ndarray) -> bool:
        return self.cosine_similarity(emb1, emb2) >= self.similarity_threshold

    def get_embeddings_batch(self, face_data: list) -> list:
        results = []
        for fd in face_data:
            embedding = self.get_embedding(fd["crop"])
            if embedding is None:
                continue
            fd["embedding"] = embedding
            results.append(fd)

        logger.debug(f"Embeddings: {len(results)}/{len(face_data)} succeeded")
        return results