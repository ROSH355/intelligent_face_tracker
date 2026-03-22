"""
Robust video input handler supporting local files and RTSP streams.
RTSP mode includes auto-reconnect and buffer flushing for real-time accuracy.
"""
import os
import cv2
import time
import logging
from src.config_loader import ConfigLoader

logger = logging.getLogger(__name__)

# How many frames to grab (discard) to flush RTSP buffer
RTSP_BUFFER_FLUSH_FRAMES = 5

# Seconds to wait before retrying a failed RTSP connection
RTSP_RETRY_DELAY = 3

# Maximum reconnection attempts before giving up
RTSP_MAX_RETRIES = 10


class VideoReader:
    def __init__(self, config: ConfigLoader):
        self.source = config.get("video", "source")
        self.is_rtsp = config.get("video", "is_rtsp")
        self.frame_skip = config.get("video", "frame_skip")
        self.resize_w = config.get("video", "resize_width")
        self.resize_h = config.get("video", "resize_height")

        self.cap = None
        self.frame_count = 0
        self._retry_count = 0
        self._open()

    def _open(self):
        """
        For RTSP: uses FFMPEG backend with TCP transport for stability.
        """
        if self.cap:
            self.cap.release()

        if self.is_rtsp:
            source = self.source
            if "rtsp://" in source and "tcp" not in source:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "rtsp_transport;tcp"
                )
            self.cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        else:
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Failed to open video source: {self.source}"
            )

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        logger.info(f"Video opened: {self.source} | {w}x{h} @ {fps}fps")
        print(f"[VideoReader] Source opened: {self.source}")
        print(f"[VideoReader] FPS: {fps:.1f}")
        print(f"[VideoReader] Resolution: {w}x{h}")

        self._retry_count = 0

    def _flush_rtsp_buffer(self):
        """
        Discards buffered RTSP frames to get the most current frame.
        """
        for _ in range(RTSP_BUFFER_FLUSH_FRAMES):
            self.cap.grab()

    def _reconnect(self) -> bool:
        """
        Attempts to reconnect to RTSP stream after failure.
        Returns:
            True if reconnection succeeded, False if max retries exceeded
        """
        self._retry_count += 1

        if self._retry_count > RTSP_MAX_RETRIES:
            logger.error(
                f"RTSP max retries ({RTSP_MAX_RETRIES}) exceeded. Giving up."
            )
            return False

        logger.warning(
            f"RTSP reconnect attempt {self._retry_count}"
            f"/{RTSP_MAX_RETRIES}..."
        )
        print(
            f"[VideoReader] Reconnecting... "
            f"({self._retry_count}/{RTSP_MAX_RETRIES})"
        )

        time.sleep(RTSP_RETRY_DELAY)

        try:
            self._open()
            return True
        except RuntimeError:
            return False

    def read_frame(self):
        if self.is_rtsp:
            self._flush_rtsp_buffer()

        while True:
            ret, frame = self.cap.read()

            if not ret:
                if self.is_rtsp:
                    logger.warning("RTSP read failed — attempting reconnect")
                    if self._reconnect():
                        continue
                    else:
                        return None, None
                else:
                    logger.info("Video file ended.")
                    return None, None

            self.frame_count += 1

            if self.frame_skip > 0:
                if self.frame_count % (self.frame_skip + 1) != 0:
                    continue

            frame = cv2.resize(frame, (self.resize_w, self.resize_h))
            return self.frame_count, frame

    def release(self):
        if self.cap:
            self.cap.release()
            logger.info("Video capture released.")
            print("[VideoReader] Released.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()