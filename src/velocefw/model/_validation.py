"""Argument checks shared by the implemented models."""

import logging
import numbers

import numpy as np

logger = logging.getLogger(__name__)


def check_positive_int(value: object, label: str, geq: float = 0) -> int:
    """Return ``value`` as an int >= `geq` (numpy integers accepted, bool rejected)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        msg = f"{label} must be an integer, got {type(value).__name__}."
        logger.error(msg)
        raise TypeError(msg)
    if value < geq:
        msg = f"{label} must be at least {geq}, got {value}."
        logger.error(msg)
        raise ValueError(msg)
    return int(value)


def check_real(value: object, label: str, *, positive: bool = False) -> float:
    """Return ``value`` as a float (numpy scalars and 0-d arrays accepted)."""
    arr = None if isinstance(value, (str, bytes)) else np.asarray(value)
    if (
        isinstance(value, bool)
        or arr is None
        or arr.ndim != 0
        or arr.dtype.kind not in "iuf"
    ):
        msg = f"{label} must be a number, got {type(value).__name__}."
        logger.error(msg)
        raise TypeError(msg)
    out = float(arr)
    if positive and not out > 0:  # also rejects nan
        msg = f"{label} must be positive, got {out}."
        logger.error(msg)
        raise ValueError(msg)
    return out
