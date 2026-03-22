"""
Handles face registration and identity matching.
Maintains an in-memory registry of known embeddings loaded from disk.
On new face: registers with unique UID, saves embedding + crop.
On known face: returns matched UID without creating new record.
"""

import os
import uuid
import logging
import numpy as np
import cv2
from datetime import datetime
from sqlalchemy.orm import Session

from src.config_loader import ConfigLoader
from src.embedder import FaceEmbedder
from src.database.models import Person

logger = logging.getLogger(__name__)


class FaceMatcher:
    def __init__(self, config: ConfigLoader, embedder: FaceEmbedder, session: Session):
        self.embedder = embedder
        self.session = session
        self.similarity_threshold = config.get("embedding", "similarity_threshold")
        self.registered_dir = config.get("storage", "registered_faces_dir")
        self.crops_dir = config.get("storage", "crops_dir")

        # In-memory registry: {person_uid: embedding_vector}
        self.registry: dict[str, np.ndarray] = {}

        # Counter for generating sequential UIDs
        self._load_existing_faces()

        print(f"[FaceMatcher] Loaded {len(self.registry)} registered face(s).")

    def _load_existing_faces(self):
        os.makedirs(self.registered_dir, exist_ok=True)

        for filename in os.listdir(self.registered_dir):
            if filename.endswith(".npy"):
                person_uid = filename.replace(".npy", "")
                emb_path = os.path.join(self.registered_dir, filename)
                try:
                    embedding = np.load(emb_path)
                    self.registry[person_uid] = embedding
                    logger.debug(f"Loaded embedding: {person_uid}")
                except Exception as e:
                    logger.warning(f"Failed to load {filename}: {e}")

    def _generate_uid(self) -> str:
        next_num = len(self.registry) + 1
        return f"PERSON_{next_num:03d}"

    def match(self, embedding: np.ndarray) -> tuple[str, bool]:
        best_uid = None
        best_score = -1.0

        for uid, registered_emb in self.registry.items():
            score = self.embedder.cosine_similarity(embedding, registered_emb)
            if score > best_score:
                best_score = score
                best_uid = uid

        if best_score >= self.similarity_threshold:
            logger.debug(f"Matched {best_uid} with score {best_score:.3f}")
            return best_uid, False

        # No match found — register as new person
        new_uid = self._generate_uid()
        self.registry[new_uid] = embedding
        logger.info(f"New person registered: {new_uid}")
        return new_uid, True

    def register_new_person(
        self,
        person_uid: str,
        embedding: np.ndarray,
        crop: np.ndarray,
        confidence: float
    ) -> Person:
        # Save embedding as .npy
        emb_path = os.path.join(self.registered_dir, f"{person_uid}.npy")
        np.save(emb_path, embedding)

        # Save crop image as .jpg (convert RGB → BGR for OpenCV)
        crop_filename = f"{person_uid}_registered.jpg"
        crop_path = os.path.join(self.crops_dir, crop_filename)
        os.makedirs(self.crops_dir, exist_ok=True)
        crop_bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        cv2.imwrite(crop_path, crop_bgr)

        # Create DB record
        now = datetime.utcnow()
        person = Person(
            person_uid=person_uid,
            first_seen=now,
            last_seen=now,
            visit_count=1,
            embedding_path=emb_path,
            crop_image_path=crop_path
        )

        try:
            self.session.add(person)
            self.session.commit()
            logger.info(f"Registered to DB: {person_uid}")
            print(f"[FaceMatcher] NEW PERSON → {person_uid} "
                  f"(confidence={confidence:.2f})")
        except Exception as e:
            self.session.rollback()
            logger.error(f"DB insert failed for {person_uid}: {e}")

        return person

    def update_last_seen(self, person_uid: str):
        """Updates last_seen timestamp for a returning person."""
        try:
            person = self.session.query(Person).filter_by(
                person_uid=person_uid
            ).first()

            if person:
                person.last_seen = datetime.utcnow()
                self.session.commit()
                logger.debug(f"Updated last_seen: {person_uid}")
        except Exception as e:
            self.session.rollback()
            logger.warning(f"Failed to update last_seen for {person_uid}: {e}")