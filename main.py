import cv2
import os
import shutil
import sqlalchemy
import logging
from src.config_loader import ConfigLoader
from src.logger import setup_logging, get_event_logger
from src.video_reader import VideoReader
from src.detector import FaceDetector
from src.face_preprocessor import FacePreprocessor
from src.embedder import FaceEmbedder
from src.matcher import FaceMatcher
from src.tracker import FaceTracker
from src.event_handler import EventHandler
from src.visitor_counter import VisitorCounter
from src.performance import PerformanceMonitor
from src.database.db import DatabaseManager

logger = logging.getLogger(__name__)


def draw_hud(frame, unique_count, active_count, fps, frame_idx):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (340, 115), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    cv2.putText(frame, f"Unique Visitors : {unique_count}",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Active on screen: {active_count}",
                (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS             : {fps}",
                (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
    cv2.putText(frame, f"Frame           : {frame_idx}",
                (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    return frame


def main():
    config = ConfigLoader("config.json")
    setup_logging(config)
    event_logger = get_event_logger(config)
    logger.info("Starting Face Tracker — Production Pipeline")

    detector    = FaceDetector(config)
    preprocessor = FacePreprocessor(config)
    embedder    = FaceEmbedder(config)
    db          = DatabaseManager(config)
    session     = db.get_session()
    matcher     = FaceMatcher(config, embedder, session)
    tracker     = FaceTracker(config)
    event_handler = EventHandler(config, session, event_logger)
    visitor_counter = VisitorCounter(session)
    perf        = PerformanceMonitor(target_fps=10.0)

    shutil.rmtree("registered_faces", ignore_errors=True)
    shutil.rmtree("data/crops", ignore_errors=True)
    os.makedirs("registered_faces", exist_ok=True)
    os.makedirs("data/crops", exist_ok=True)
    session.execute(sqlalchemy.text(
        "DELETE FROM face_events; DELETE FROM persons; "
        "DELETE FROM visitor_log;"
    ))
    session.commit()

    logger.info("All components initialized — processing started")

    with VideoReader(config) as reader:
        frame_count = 0

        while True:
            idx, frame = reader.read_frame()
            if frame is None:
                print("Stream ended.")
                break

            perf.start_frame()

            #Stage 1: Detection
            perf.start_stage()
            detections = detector.detect(frame)
            perf.end_stage("detection")

            # Early exit if nothing detected
            if not detections:
                event_handler.check_exits(idx)
                perf.end_frame()
                frame_count += 1
                cv2.imshow("Face Tracker", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            #Stage 2: Tracking 
            perf.start_stage()
            tracked = tracker.update(detections, frame.shape[:2])
            perf.end_stage("tracking")

            #Stage 3: Cropping 
            perf.start_stage()
            face_data = preprocessor.crop_all(frame, tracked)
            perf.end_stage("cropping")

            #Early exit if all crops were too small
            if not face_data:
                event_handler.check_exits(idx)
                perf.end_frame()
                frame_count += 1
                continue

            #Stage 4: Embedding 
            perf.start_stage()
            face_data = embedder.get_embeddings_batch(face_data)
            perf.end_stage("embedding")

            display = frame.copy()

            for fd in face_data:
                track_id = fd.get("track_id")
                if track_id is None:
                    continue

                #Stage 5: Matching 
                perf.start_stage()
                if tracker.is_registered(track_id):
                    person_uid = tracker.get_person(track_id)
                    is_new = False
                else:
                    person_uid, is_new = matcher.match(fd["embedding"])
                    tracker.assign_person(track_id, person_uid)
                    if is_new:
                        matcher.register_new_person(
                            person_uid, fd["embedding"],
                            fd["crop"], fd["confidence"]
                        )
                perf.end_stage("matching")

                #Stage 6: Events+DB
                perf.start_stage()
                if track_id not in event_handler.active_tracks:
                    is_new_unique = visitor_counter.record_entry(person_uid)
                    if is_new_unique:
                        logger.info(
                            f"NEW UNIQUE VISITOR: {person_uid} | "
                            f"Total: {visitor_counter.unique_count}"
                        )

                event_handler.on_detection(
                    track_id=track_id,
                    person_uid=person_uid,
                    frame_number=idx,
                    confidence=fd["confidence"],
                    bbox=fd["bbox"],
                    crop=fd["crop"]
                )
                perf.end_stage("db_write")

                #Annotate frame
                x1, y1, x2, y2 = fd["bbox"]
                color = (0, 255, 255) if is_new else (0, 255, 0)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    display, f"{person_uid}",
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )

            event_handler.check_exits(idx)
            perf.end_frame()
            frame_count += 1

            #Draw HUD
            display = draw_hud(
                display,
                visitor_counter.unique_count,
                event_handler.active_count,
                perf.current_fps,
                idx
            )

            #Log every 30 frames
            if frame_count % 30 == 0:
                perf.log_report()
                print(
                    f"[Frame {idx}] "
                    f"FPS: {perf.current_fps} | "
                    f"Unique: {visitor_counter.unique_count} | "
                    f"Active: {event_handler.active_count} | "
                    f"Frame: {perf.avg_frame_ms}ms"
                )

            cv2.imshow("Face Tracker", display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Quit.")
                break

    perf.print_report()
    visitor_counter.save_to_db()
    visitor_counter.print_summary()
    logger.info("Shutdown complete")

    session.close()
    db.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()