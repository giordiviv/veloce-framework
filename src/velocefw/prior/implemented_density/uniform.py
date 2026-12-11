"""Uniform density implementation."""

from __future__ import annotations

import logging

import numpy as np

from velocefw.prior.density import BaseDensity

logger = logging.getLogger(__name__)


class UniformDensity(BaseDensity):
    """Uniform density.

    Half-open intervals: only lower bound is included.
    """

    def __init__(
        self,
        var_names: list[str],
        domain: dict[str, tuple[float, float]],
    ) -> None:
        """Initialize a uniform density over the variables ``domain``.

        Only the lower bound is included. Half-open interval.
        """
        # Check inputs
        if set(var_names) != set(domain.keys()) or len(var_names) != len(domain):
            msg = "UniformDensity: domain and var_names do not coincide."
            msg += f" Got: {var_names} and {list(domain.keys())}"
            logger.error(msg)
            raise ValueError(msg)
        for var_name in var_names:
            lo, hi = domain[var_name]
            if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
                msg = f"UniformDensity: {var_name} needs finite lo < hi."
                msg += f" Got ({lo}, {hi})."
                logger.error(msg)
                raise ValueError(msg)

        self.var_names = var_names
        self.domain = domain
        # Preserve variable order
        self._lower = np.asarray([domain[v][0] for v in self.var_names], dtype=float)
        self._upper = np.asarray([domain[v][1] for v in self.var_names], dtype=float)
        # Calculate log volume
        self._log_volume = float(np.sum(np.log(self._upper - self._lower)))

    @classmethod
    def from_domain(cls, domain: dict[str, tuple[float, float]]) -> UniformDensity:
        """Initialize UniformDensity from domain."""
        return cls(list(domain.keys()), domain)

    def log_pdf(self, values: np.ndarray) -> np.ndarray:
        """Evaluate the normalized log density at values (n, k).

        With n the number of points to evaluate and k the number of dimensions:
            (n, k) -> (n,)
        with columns in the order of ``var_names``.

        It returns ``-inf`` outside domain.

        Parameters
        ----------
        values : np.ndarray - shape(n, k)
            Array (at least 2D) of the points at which to evaluate the log density.

        """
        values = self.check_input_shape(values)
        inside = np.all((values >= self._lower) & (values < self._upper), axis=1)
        # -_log_volume is equivalent to 1/_log_volume
        return np.where(inside, -self._log_volume, -np.inf)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Generate random samples from the uniform density."""
        return rng.uniform(self._lower, self._upper, (n, len(self.var_names)))


class UniformDensity1D(UniformDensity):
    """1-D UniformDensity."""

    def __init__(self, var_name: str, lo: float, hi: float) -> None:
        """Initialize 1-D uniform density."""
        domain = {var_name: (lo, hi)}
        super().__init__([var_name], domain)
