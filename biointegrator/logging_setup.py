"""Logging configuration for the whole package (V1 debt D6).

V1 printed one line per synapse update (``functions.py:379,392``), which at
223 synapses x 160 epochs x 256 patterns is an I/O disaster and forced callers
to wrap training in a hand-rolled ``HiddenPrints``/``SilenceStdout`` context
manager.  In V2 the library never prints: it logs, and the default level is
``WARNING``, so a normal run is silent while still being inspectable.

Library code must obtain loggers through :func:`get_logger` and must never
call :func:`print`.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Final, TextIO

LOGGER_NAME: Final[str] = "biointegrator"

#: Default level.  Override with the ``BIOINTEGRATOR_LOG_LEVEL`` env var.
DEFAULT_LEVEL: Final[str] = "WARNING"

#: Levels that are noisier than per-update tracing but still useful for
#: debugging plasticity: ``BIOINTEGRATOR_LOG_LEVEL=DEBUG``.
VERBOSE_LEVEL: Final[str] = "DEBUG"

_FORMAT: Final[str] = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATE_FORMAT: Final[str] = "%H:%M:%S"

_configured = False


def configure_logging(
    level: str | int | None = None,
    stream: TextIO | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configure the package root logger.

    Parameters
    ----------
    level:
        Level name or numeric level.  Defaults to ``BIOINTEGRATOR_LOG_LEVEL``
        and then to :data:`DEFAULT_LEVEL`.
    stream:
        Destination stream, default :data:`sys.stderr`.
    force:
        Re-apply the handler even if logging was already configured.

    Returns
    -------
    logging.Logger
        The package root logger.
    """
    global _configured
    logger = logging.getLogger(LOGGER_NAME)

    if _configured and not force:
        if level is not None:
            logger.setLevel(level)
        return logger

    if level is None:
        level = os.environ.get("BIOINTEGRATOR_LOG_LEVEL", DEFAULT_LEVEL)

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT))

    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(level)
    # Do not duplicate records through the stdlib root logger.
    logger.propagate = False
    _configured = True
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger of the package logger.

    Parameters
    ----------
    name:
        Dotted suffix, typically ``__name__``.  ``None`` returns the package
        root logger.
    """
    if not _configured:
        configure_logging()
    if not name or name == LOGGER_NAME:
        return logging.getLogger(LOGGER_NAME)
    if name.startswith(LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def set_level(level: str | int) -> None:
    """Change the level of the package logger at run time."""
    configure_logging(level=level, force=False)


__all__ = [
    "LOGGER_NAME",
    "DEFAULT_LEVEL",
    "VERBOSE_LEVEL",
    "configure_logging",
    "get_logger",
    "set_level",
]
