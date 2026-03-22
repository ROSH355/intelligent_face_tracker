"""
Wraps ByteTrack via supervision library for face tracking across frames.
Assigns stable track IDs to detected faces, persisting identity across frames.
"""

import numpy as np
import logging
import supervision as sv
from src.config_loader import ConfigLoader

logger = logging.getLogger(__name__)


class FaceTracker:
    def __init__(self, config: ConfigLoader):
        max_disappeared = config.get("tracking", "max_disappeared")

        self.tracker = sv.ByteTrack(
            lost_track_buffer=max_disappeared
        )

        # Maps track_id → person_uid (set after first embedding match)
        self.track_to_person: dict[int, str] = {}

        # Track IDs we have already registered (avoid re-registering)
        self.registered_tracks: set[int] = set()

        print(f"[FaceTracker] ByteTrack initialized. "
              f"lost_track_buffer={max_disappeared}")

    def update(self, detections: list[dict], frame_shape: tuple) -> list[dict]:
        if not detections:
            # Feed empty detections to keep tracker state updated
            empty = sv.Detections.empty()
            self.tracker.update_with_detections(empty)
            return []

        # Convert our detection format to supervision Detections
        boxes = np.array([d["bbox"] for d in detections], dtype=np.float32)
        confidences = np.array([d["confidence"] for d in detections], dtype=np.float32)

        sv_detections = sv.Detections(
            xyxy=boxes,
            confidence=confidences
        )

        # Run ByteTrack update
        tracked = self.tracker.update_with_detections(sv_detections)

        if len(tracked) == 0:
            return []

        # Map tracked boxes back to original detections
        results = []
        for i in range(len(tracked)):
            track_id = int(tracked.tracker_id[i])
            tracked_bbox = tracked.xyxy[i].tolist()
            tracked_conf = float(tracked.confidence[i]) if tracked.confidence is not None else 0.0

            results.append({
                "bbox": [int(x) for x in tracked_bbox],
                "confidence": tracked_conf,
                "track_id": track_id
            })

        logger.debug(f"Tracking {len(results)} face(s) this frame")
        return results

    def assign_person(self, track_id: int, person_uid: str):
        """Links a tracker ID to a registered person UID."""
        self.track_to_person[track_id] = person_uid
        self.registered_tracks.add(track_id)

    def get_person(self, track_id: int) -> str | None:
        """Returns person UID for a track ID, or None if not yet assigned."""
        return self.track_to_person.get(track_id)

    def is_registered(self, track_id: int) -> bool:
        """Returns True if this track has already been matched/registered."""
        return track_id in self.registered_tracks