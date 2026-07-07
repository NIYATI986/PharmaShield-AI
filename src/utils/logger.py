"""
Centralized logging utility for PharmaShield AI.

Provides a single configured logger instance used across every module so that
all pipeline stages (preprocessing, OCR, NLP, scoring, ML inference, API
requests) are traceable in one consistent log format -- essential for
debugging production incidents and for audit trails required in healthcare
compliance settings.
"""

import logging
import os
from logging.handlers import RotatingFileHandler


def get_logger(name: str, log_file: str = "logs/pharmashield.log", level: str = "INFO") -> logging.Logger:
    """
    Create (or fetch) a logger with both console and rotating file handlers.

    Args:
        name: Usually __name__ of the calling module.
        log_file: Path to the log file (created if missing).
        level: Logging level string, e.g. "INFO", "DEBUG".

    Returns:
        A configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Already configured (avoids duplicate handlers on re-import).
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    file_handler = RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False

    return logger
