"""
Detects ENTRY and EXIT events for tracked faces.
Logs to DB, events.log file, and console simultaneously.
"""

import logging
import os
import cv2
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy.orm import Session

from src.config_loader import ConfigLoader
from src.database.models import FaceEvent, Person

logger = logging.getLogger(__name__)


class EventHandler:
    def __init__(self, config: ConfigLoader, session: Session, event_logger=None):
        self.session = session
        self.exit_timeout = config.get("tracking", "exit_timeout_seconds")
        self.crops_dir = config.get("storage", "crops_dir")
        self.event_logger = event_logger or logging.getLogger("face_tracker.events")
        os.makedirs(self.crops_dir, exist_ok=True)

        # Active tracks: {track_id: {"person_uid", "last_seen"}}
        self.active_tracks: dict[int, dict] = {}

        print(f"[EventHandler] Initialized. Exit timeout: {self.exit_timeout}s")

    def on_detection(
        self,
        track_id: int,
        person_uid: str,
        frame_number: int,
        confidence: float,
        bbox: list,
        crop: np.ndarray
    ):
        now = datetime.utcnow()

        if track_id not in self.active_tracks:
            self.active_tracks[track_id] = {
                "person_uid": person_uid,
                "last_seen": now
            }

            crop_path = self._save_crop(person_uid, frame_number, crop, "entry")
            self._log_event(
                person_uid=person_uid,
                event_type="ENTRY",
                frame_number=frame_number,
                confidence=confidence,
                bbox=bbox,
                crop_path=crop_path
            )
            self._increment_visit_count(person_uid)

            msg = (f"ENTRY | person={person_uid} | track={track_id} | "
                   f"frame={frame_number} | conf={confidence:.2f}")
            self.event_logger.info(msg)
            print(f"[EventHandler] ENTRY → {person_uid} "
                  f"[Track {track_id}] Frame {frame_number}")
        else:
            self.active_tracks[track_id]["last_seen"] = now

    def check_exits(self, frame_number: int):
        """
        Scans all active tracks and fires EXIT for timed-out tracks.
        """
        now = datetime.utcnow()
        timeout = timedelta(seconds=self.exit_timeout)
        exited = []

        for track_id, info in self.active_tracks.items():
            if now - info["last_seen"] >= timeout:
                person_uid = info["person_uid"]
                elapsed = (now - info["last_seen"]).seconds

                self._log_event(
                    person_uid=person_uid,
                    event_type="EXIT",
                    frame_number=frame_number,
                    confidence=0.0,
                    bbox=[0, 0, 0, 0],
                    crop_path=None
                )

                msg = (f"EXIT  | person={person_uid} | track={track_id} | "
                       f"frame={frame_number} | after={elapsed}s")
                self.event_logger.info(msg)
                print(f"[EventHandler] EXIT → {person_uid} "
                      f"[Track {track_id}] Frame {frame_number} "
                      f"(after {elapsed}s)")
                exited.append(track_id)

        for track_id in exited:
            del self.active_tracks[track_id]

    def _log_event(self, person_uid, event_type, frame_number,
                   confidence, bbox, crop_path):
        """Writes FaceEvent to database."""
        try:
            event = FaceEvent(
                person_uid=person_uid,
                event_type=event_type,
                timestamp=datetime.utcnow(),
                frame_number=frame_number,
                confidence=confidence,
                crop_image_path=crop_path or "",
                bbox_x1=bbox[0], bbox_y1=bbox[1],
                bbox_x2=bbox[2], bbox_y2=bbox[3]
            )
            self.session.add(event)
            self.session.commit()
        except Exception as e:
            self.session.rollback()
            logger.error(f"DB event log failed: {e}")

    def _save_crop(self, person_uid, frame_number, crop, event_type):
        filename = f"{person_uid}_{event_type}_frame{frame_number}.jpg"
        path = os.path.join(self.crops_dir, filename)
        try:
            crop_bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            cv2.imwrite(path, crop_bgr)
        except Exception as e:
            logger.warning(f"Crop save failed: {e}")
        return path

    def _increment_visit_count(self, person_uid):
        """Updates visit count and last_seen for person."""
        try:
            person = self.session.query(Person).filter_by(
                person_uid=person_uid
            ).first()
            if person:
                person.visit_count += 1
                person.last_seen = datetime.utcnow()
                self.session.commit()
        except Exception as e:
            self.session.rollback()
            logger.warning(f"Visit count update failed: {e}")

    @property
    def active_count(self):
        return len(self.active_tracks)