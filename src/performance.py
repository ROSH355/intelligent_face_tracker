"""
Tracks per-stage latency and overall pipeline throughput.
Provides adaptive frame skipping based on real-time FPS.
"""

import time
import logging
from collections import deque

logger = logging.getLogger(__name__)


class PerformanceMonitor:
    def __init__(self, target_fps: float = 10.0, window_size: int = 30):
        self.target_fps = target_fps
        self.window_size = window_size

        # Rolling window of frame processing times
        self.frame_times: deque = deque(maxlen=window_size)

        # Per-stage timing storage
        self.stage_times: dict[str, deque] = {
            "detection":  deque(maxlen=window_size),
            "tracking":   deque(maxlen=window_size),
            "cropping":   deque(maxlen=window_size),
            "embedding":  deque(maxlen=window_size),
            "matching":   deque(maxlen=window_size),
            "db_write":   deque(maxlen=window_size),
        }

        self._frame_start: float = 0.0
        self._stage_start: float = 0.0
        self._total_frames: int = 0
        self._skipped_frames: int = 0

        print(f"[PerformanceMonitor] Target FPS: {target_fps}")

    def start_frame(self):
        self._frame_start = time.perf_counter()

    def end_frame(self):
        elapsed = time.perf_counter() - self._frame_start
        self.frame_times.append(elapsed)
        self._total_frames += 1

    def start_stage(self):
        self._stage_start = time.perf_counter()

    def end_stage(self, stage_name: str):
        elapsed = time.perf_counter() - self._stage_start
        if stage_name in self.stage_times:
            self.stage_times[stage_name].append(elapsed)

    @property
    def current_fps(self) -> float:
        """Returns rolling average FPS over last window_size frames."""
        if len(self.frame_times) < 2:
            return 0.0
        avg_time = sum(self.frame_times) / len(self.frame_times)
        return round(1.0 / avg_time if avg_time > 0 else 0.0, 2)

    @property
    def avg_frame_ms(self) -> float:
        if not self.frame_times:
            return 0.0
        return round(
            (sum(self.frame_times) / len(self.frame_times)) * 1000, 1
        )

    def should_skip_frame(self) -> bool:
        """
        Adaptive frame skipping.
        Returns True if pipeline is running behind target FPS
        and this frame should be skipped to catch up.
        """
        if len(self.frame_times) < 5:
            return False
        return self.current_fps < (self.target_fps * 0.7)

    def record_skip(self):
        """Records that a frame was skipped."""
        self._skipped_frames += 1

    def get_stage_avg_ms(self, stage: str) -> float:
        """Returns average latency for a specific stage in ms."""
        times = self.stage_times.get(stage, deque())
        if not times:
            return 0.0
        return round((sum(times) / len(times)) * 1000, 1)

    def print_report(self):
        """Prints a formatted performance report."""
        print("\n" + "=" * 55)
        print("         PERFORMANCE REPORT")
        print("=" * 55)
        print(f"  Total Frames Processed : {self._total_frames}")
        print(f"  Frames Skipped         : {self._skipped_frames}")
        print(f"  Avg FPS                : {self.current_fps}")
        print(f"  Avg Frame Time         : {self.avg_frame_ms} ms")
        print("-" * 55)
        print("  Per-Stage Breakdown:")
        for stage, times in self.stage_times.items():
            if times:
                avg_ms = round(
                    (sum(times) / len(times)) * 1000, 1
                )
                bar = "█" * int(avg_ms / 5)
                print(f"    {stage:<12} : {avg_ms:>7.1f} ms  {bar}")
        print("=" * 55 + "\n")

    def log_report(self):
        logger.info(
            f"Performance | FPS: {self.current_fps} | "
            f"Frame: {self.avg_frame_ms}ms | "
            f"Detection: {self.get_stage_avg_ms('detection')}ms | "
            f"Embedding: {self.get_stage_avg_ms('embedding')}ms"
        )