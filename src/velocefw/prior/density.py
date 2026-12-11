"""Framework for density estimation."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)


def pad_domain(values: np.ndarray, padding: float) -> tuple[float, float]:
    """Return array extremes after padding them by a percentage.

    Parameters
    ----------
    values : np.ndarray
        Array whose extremes will be padded.
    padding : float
        Percentage of difference of the extremes that will be padded on both sides.

    Returns
    -------
    tuple[float, float]
        Padded extremes.

    """
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    pad = padding * (hi - lo)
    return lo - pad, hi + pad


class BaseDensity(ABC):
    """Abstract class for density estimation classes.

    Parameters
    ----------
    var_names: list[str]
        List of variable names.
    domain: dict[str, tuple[float, float]]
        Domain for each variable (min, max).

    Methods
    -------
    log_pdf: Evaluate log density at point (abstract).
    pdf: Evaluate density using ``log_pdf``.
    sample: Sample the density distribution (NotImplementedError).

    """

    var_names: list[str]
    domain: dict[str, tuple[float, float]]

    @abstractmethod
    def log_pdf(self, values: np.ndarray) -> np.ndarray:
        """Evaluate the log density at values (n, k).

        With n the number of points to evaluate and k the number of dimensions:
            (n, k) -> (n,)
        with columns in the order of ``var_names``.

        It returns ``-inf`` outside domain.

        Parameters
        ----------
        values : np.ndarray - shape(n, k)
            Array (at least 2D) of the points at which to evaluate the log density.

        """
        ...

    def sample(
        self,
        rng: np.random.Generator,
        n: int,
    ) -> np.ndarray:  # (n, len(var_names))
        """Sample the probability density function."""
        del rng, n
        msg = f"{type(self).__name__} cannot be sampled."
        logger.error(msg)
        raise NotImplementedError(msg)

    # Utility and implemented functions -----------------------------------------------
    def pdf(self, values: np.ndarray) -> np.ndarray:
        """Evaluate the density at values (n, k) using ``log_pdf``.

        With n the number of points to evaluate and k the number of dimensions:
            (n, k) -> (n,)
        with columns in the order of var_names

        It returns -inf outside domain.

        Parameters
        ----------
        values : np.ndarray - shape(n, k)
            Array (at least 2D) of the points at which to evaluate the log density.

        """
        return np.exp(self.log_pdf(values))

    def _to_array(self, values: Mapping[str, float]) -> np.ndarray:
        """Check the keys and order the values as ``var_names``: shape (1, k)."""
        unknown = [v for v in values if v not in self.var_names]
        missing = [v for v in self.var_names if v not in values]
        if unknown or missing:
            msg = f"Expected exactly {self.var_names};"
            msg += f" unknown {unknown}, missing {missing}."
            logger.error(msg)
            raise ValueError(msg)
        return np.array([[values[v] for v in self.var_names]], dtype=float)

    def log_pdf_at(self, **values: float) -> float:
        """Evaluate one point by name (convenience function)."""
        return float(self.log_pdf(self._to_array(values))[0])

    def check_input_shape(self, points: np.ndarray) -> np.ndarray:
        """Check input array follow strict shape rule.

        - A (n, ) input array is allowed only for 1-D densities.
        - The number of columns must match the number of dimensions.
        - A higher number of dimensions of the array is not accepted.

        """
        points = np.asarray(points, float)
        if points.ndim == 1 and len(self.var_names) == 1:
            points = points[:, None]  # (n,) allowed only for 1-D densities
        if points.ndim != 2 or points.shape[1] != len(self.var_names):  # noqa: PLR2004
            msg = f"Expected (n, {len(self.var_names)}), got {points.shape}."
            raise ValueError(msg)
        return points
