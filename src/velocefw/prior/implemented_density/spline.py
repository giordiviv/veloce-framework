"""Fast 1-D density: cubic spline of the log density of another density."""

from __future__ import annotations

import logging

import numpy as np
from scipy.integrate import cumulative_simpson, simpson
from scipy.interpolate import CubicSpline

from velocefw.prior.density import BaseDensity

logger = logging.getLogger(__name__)


class SplineDensity(BaseDensity):
    """Fast copy of a 1-D density, for use inside optimisation or MCMC loops.

    The source's log density is evaluated once on a regular grid over its
    domain, normalised on that grid, and interpolated with a cubic spline.
    One evaluation then is faster(O(1)) whatever the source is (a KDE costs
    O(number of training points) per call).

    The source is not kept: the spline is self-contained and small to pickle.
    """

    def __init__(self, source: BaseDensity, n_grid: int = 1000) -> None:
        """Build the spline from ``source``.

        Parameters
        ----------
        source : BaseDensity
            Any density with exactly one variable and a finite ``domain``.
        n_grid : int, optional
            Number of grid points over the domain. Default: 1000.

        Raises
        ------
        ValueError
            When ``source`` is not 1-D, ``n_grid < 4``, or the source's log
            density is not finite everywhere on its domain.

        """
        if len(source.var_names) != 1:
            msg = f"SplineDensity needs a 1-D density, got {source.var_names}."
            logger.error(msg)
            raise ValueError(msg)
        # CubicSpline needs at least 4 points for 'not-a-knot'
        if n_grid < 4:  # noqa: PLR2004
            msg = f"n_grid must be at least 4, got {n_grid}."
            msg += " CubicSpline needs at least 4 points."
            logger.error(msg)
            raise ValueError(msg)

        (var,) = source.var_names
        lower, upper = source.domain[var]
        grid = np.linspace(lower, upper, n_grid)
        log_density = np.asarray(source.log_pdf(grid[:, None]), float)

        # The log density must be finite everywhere
        not_finite = ~np.isfinite(log_density)
        if np.any(not_finite):
            msg = f"Log density of {var!r} is not finite at {not_finite.sum()} grid"
            msg += f" points (first at {grid[not_finite][0]:.6g})."
            logger.error(msg)
            raise ValueError(msg)

        # Normalize log density on the grid (spline integrates to 1).
        # - subtract the peak before exp() to avoid under/overflow.
        # - divide density by the result of the integral
        peak = np.max(log_density, axis=None)
        integral_scaled = simpson(np.exp(log_density - peak), x=grid)
        log_integral = peak + np.log(integral_scaled)
        log_density -= log_integral

        self.var_names = [var]
        self.domain = {var: (float(lower), float(upper))}
        # Log of the source's integral over the domain: ~0 for a normalised
        # source (useful as a check), the missing constant otherwise.
        self.log_integral = float(log_integral)

        self.lower, self.upper = float(lower), float(upper)
        self._grid = grid
        self._log_density_spline = CubicSpline(grid, log_density)

        # Cumulative distribution on the grid
        # Useful later for ppf and sampling.
        cdf = cumulative_simpson(np.exp(log_density), x=grid, initial=0.0)
        self._cdf = cdf / cdf[-1]  # exactly 0 at lower and 1 at upper

    def log_pdf(self, values: np.ndarray) -> np.ndarray:
        """Evaluate the normalized log density at values (n, ) for the spline.

        It returns ``-inf`` outside domain.

        Parameters
        ----------
        values : np.ndarray - shape(n, k)
            Array (at least 2D) of the points at which to evaluate the log density.

        """
        """Normalised log density at one point; -inf outside ``domain``."""
        values = self.check_input_shape(values)
        inside = (values >= self.lower) & (values <= self.upper)
        return np.where(inside, self._log_density_spline(values), -np.inf)

    def ppf(self, quantiles: np.ndarray) -> np.ndarray:
        """Inverse CDF: the value below which a fraction ``quantiles`` of the mass lies.

        Accepts any array of numbers in [0, 1], e.g. a Latin hypercube column.
        """
        quantiles = np.asarray(quantiles, float)
        if np.any((quantiles < 0) | (quantiles > 1)):
            msg = "Quantiles must be in [0, 1]."
            logger.error(msg)
            raise ValueError(msg)
        return np.interp(quantiles, self._cdf, self._grid)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draw n samples, shape (n, 1), by inverting the CDF."""
        return self.ppf(rng.uniform(size=n))[:, None]
