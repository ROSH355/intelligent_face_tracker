"""
Centralized logging setup.
Configures simultaneous logging to console and rotating log file.
"""

import logging
import os
from logging.handlers import RotatingFileHandler
from src.config_loader import ConfigLoader


def setup_logging(config: ConfigLoader) -> logging.Logger:
    log_level_str = config.get("logging", "level")
    log_file = config.get("logging", "log_file")

    # Ensure log directory exists
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    log_level = getattr(logging, log_level_str.upper(), logging.INFO)

    # Structured log format
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Remove existing handlers to avoid duplicates on re-init
    root_logger.handlers.clear()

    # Console handler — INFO and above
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Rotating file handler — all levels
    # Max 5MB per file, keep 3 backups
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    root_logger.info("=" * 60)
    root_logger.info("Face Tracker System Starting")
    root_logger.info("=" * 60)

    print(f"[Logger] Logging to: {log_file} (level={log_level_str})")
    return root_logger


def get_event_logger(config: ConfigLoader) -> logging.Logger:
    log_dir = os.path.dirname(config.get("logging", "log_file"))
    event_log_path = os.path.join(log_dir, "events.log")

    event_logger = logging.getLogger("face_tracker.events")
    event_logger.setLevel(logging.INFO)
    event_logger.propagate = False 

    if not event_logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler = RotatingFileHandler(
            event_log_path,
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8"
        )
        handler.setFormatter(formatter)
        event_logger.addHandler(handler)

    print(f"[Logger] Event log: {event_log_path}")
    return event_logger