"""Centralized logging and warning configuration for the Schrödinger Equation Solver."""

import logging
from typing import List, Optional, Union
import warnings


ROOT_LOGGER_NAME: str = "schrodinger"


class InMemoryLogHandler(logging.Handler):
    """Captures structured execution logs for inclusion in scientific reports."""

    def __init__(self, max_records: int = 2000):
        super().__init__()
        self.max_records = max(10, int(max_records))
        self.records: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        self.records.append(msg)
        if len(self.records) > self.max_records:
            self.records.pop(0)

    def clear(self) -> None:
        self.records.clear()


def configure_logging(
    level: Union[int, str] = logging.INFO,
    log_format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    capture_in_memory: bool = False
) -> logging.Logger:
    """Configures the package root logger with a consistent formatter and optional capture buffer."""
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    if isinstance(level, str):
        resolved = getattr(logging, level.upper(), None)
        if not isinstance(resolved, int):
            raise ValueError(f"Invalid log level '{level}'.")
        level_int = resolved
    else:
        level_int = int(level)

    logger.setLevel(level_int)
    formatter = logging.Formatter(log_format)

    if not logger.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    else:
        for h in logger.handlers:
            h.setFormatter(formatter)

    if capture_in_memory and not any(isinstance(h, InMemoryLogHandler) for h in logger.handlers):
        mem_handler = InMemoryLogHandler()
        mem_handler.setFormatter(formatter)
        logger.addHandler(mem_handler)

    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Returns a child logger under the centralized `schrodinger` namespace."""
    if not name or name == ROOT_LOGGER_NAME:
        return logging.getLogger(ROOT_LOGGER_NAME)
    if name.startswith(f"{ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


def emit_numerical_warning(message, category=RuntimeWarning, *args) -> None:
    """Emits a user-visible numerical warning and records it in the centralized logger."""
    if isinstance(message, logging.Logger):
        logger_obj = message
        msg_str = str(category)
        warn_cat = args[0] if args else RuntimeWarning
        logger_obj.warning(msg_str)
        warnings.warn(msg_str, category=warn_cat, stacklevel=2)
    else:
        get_logger("numerical").warning(str(message))
        warn_cat = category if isinstance(category, type) and issubclass(category, Warning) else RuntimeWarning
        warnings.warn(str(message), category=warn_cat, stacklevel=2)
