"""KDE probability density functions."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import logsumexp, ndtr
from scipy.stats import truncnorm
from statsmodels.nonparametric.api import KDEMultivariate

from velocefw.prior.density import BaseDensity, pad_domain

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd

logger = logging.getLogger(__name__)


class TruncatedGaussianMixture:
    """Weighted sum of Gaussian distributions cut to a box and normalized.

    Used for Gaussian KDE cut to a domain.

    For a point `y` within the domain ([lower, upper]) the probability is determined as:
        p(y) = sum_i w_i N(y; center_i, bw)/Z
    where Z = sum_i w_i P_i, with P_i as the fraction of the component `i` that
    lies within the limits.

    The weights `w_i` are equal (1/N) for a normal KDE. When one fixes certain
    dimensions of the KDE at specific values (x0) the weights `w_i` account for
    the distance of all points to x0 (w_i ~ K(x0 - X_i)).
    """

    def __init__(
        self,
        centers: np.ndarray,
        bandwidths: np.ndarray,
        log_weights: np.ndarray,
        lower: list[float],
        upper: list[float],
    ) -> None:
        """Initialize the truncated Gaussian mixture.

        Parameters
        ----------
        centers: np.ndarray(N, k)
            Training points, one Gaussian centered on each.
        bandwidths: np.ndarray(k, )
            Standard deviation of the Gaussian per each variable.
        log_weights: np.ndarray(N, )
            Log of each component's weight (not normalized)
        lower:  list[float] (size = k)
            Lower limits of the box.
        upper: list[float] (size = k)
            Upper limits of the box.

        """
        self.centers = np.asarray(centers, float)
        self.bandwidths = np.asarray(bandwidths, float)
        self.lower = np.asarray(lower, float)
        self.upper = np.asarray(upper, float)

        # Box edges measured in standard deviations from each centre, (N, k).
        self._lower_std = (self.lower - self.centers) / self.bandwidths
        self._upper_std = (self.upper - self.centers) / self.bandwidths

        # Determine log P_i (shape (N, ))
        # The kernel is a product over variables (k or axis=1), so the fraction inside
        # the box is a product of 1-D fractions: a sum of logs.
        log_fraction_inside = np.sum(
            np.log(ndtr(self._upper_std) - ndtr(self._lower_std)),
            axis=1,
        )

        # Make the weights w_i sum to 1: the uncut mixture then integrates to 1.
        # Since we are using log_w_i the formula is:
        log_weights = np.asarray(log_weights, float)
        log_weights = log_weights - logsumexp(log_weights)

        # log Z: mass that remains after cutting at the box.
        log_mass_inside = logsumexp(log_weights + log_fraction_inside)

        # Part of log p(y) that does not depend on y, one value per component:
        # (obtained by logging inside the sum)
        # log w_i - log Z - log(product_j sqrt(2 pi) h_j)
        self._log_component_constant = (
            log_weights
            - log_mass_inside
            - np.sum(np.log(np.sqrt(2 * np.pi) * self.bandwidths))
        )

        # Probability that a sample is drawn from component i: w_i P_i / Z.
        probs = np.exp(log_weights + log_fraction_inside - log_mass_inside)
        # Ensure normalization is not round-off incorrectly
        self._component_draw_probs = probs / probs.sum()

    def log_pdf(self, points: np.ndarray) -> np.ndarray:
        """Normalised log density at points; -inf outside the box."""
        # Input points (n, k)
        points = np.atleast_2d(np.asarray(points, float))
        # Distance of every point to every centre, in standard deviations: (n, N, k).
        dist_std = (points[:, None, :] - self.centers[None, :, :]) / self.bandwidths
        # log of each component's contribution at each point: (n, N).
        log_contrib = self._log_component_constant - 0.5 * np.sum(dist_std**2, axis=-1)
        # log of the sum over components (n, )
        log_density = logsumexp(log_contrib, axis=1)
        inside = np.all((points >= self.lower) & (points <= self.upper), axis=1)
        # if outside return -np.inf
        return np.where(inside, log_density, -np.inf)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Exact draws (n, k) from the cut density."""
        # Choose a component, in proportion to its mass inside the box.
        chosen = rng.choice(len(self.centers), size=n, p=self._component_draw_probs)
        # Draw from that Gaussian, cut to the box (independently per variable).
        return truncnorm.rvs(
            self._lower_std[chosen],
            self._upper_std[chosen],
            loc=self.centers[chosen],
            scale=self.bandwidths,
            random_state=rng,
        )


class KDEDensity(BaseDensity):
    """N-dimensional kernel density estimate over a named set of variables."""

    def __init__(
        self,
        var_names: list[str],
        bw: str | np.ndarray | list | float = "normal_reference",
        padding: float = 0.1,
    ) -> None:
        """N-dimensional kernel density estimate over a named set of variables.

        Parameters
        ----------
        var_names : list[str]
            Names of the variables, in the order they appear in the training data.
        bw : str or array-like, optional
            Bandwidth selection method passed to
            ``statsmodels.nonparametric.KDEMultivariate``.
            ``"normal_reference"`` is fast; ``"cv_ml"`` is cross-validated.
        padding : float, optional
            Padding add to the domain of the variables to avoid cutting the
            distribution right at the extreme values.
            Specified as a percentage of the difference between extremes.
            Default: 0.1.

        """
        self.var_names = var_names
        self.domain: dict[str, tuple[float, float]] = {}
        if isinstance(bw, list | float | int):
            bw = np.array(bw)
        self.bw = bw
        self.padding = padding
        self._kde: KDEMultivariate | None = None
        self._data: np.ndarray | None = None
        self._mixture: TruncatedGaussianMixture | None = None

    @property
    def is_fitted(self) -> bool:
        """Whether ``fit`` has been called."""
        kde_exists = isinstance(self._kde, KDEMultivariate)
        mixture_exists = isinstance(self._mixture, TruncatedGaussianMixture)
        return kde_exists and mixture_exists

    @property
    def kde(self) -> KDEMultivariate:
        """Fitted KDE (KDEMultivariate)."""
        if self._kde is None:
            msg = "KDEDensity is not fitted — call ``fit`` method first."
            logger.error(msg)
            raise RuntimeError(msg)
        return self._kde

    @property
    def mixture(self) -> TruncatedGaussianMixture:
        """Fitted KDE cut by the domain."""
        if self._mixture is None:
            msg = "KDEDensity is not fitted — call ``fit`` method first."
            logger.error(msg)
            raise RuntimeError(msg)
        return self._mixture

    @property
    def data(self) -> np.ndarray:
        """Data used to fit the KDE."""
        if self._data is None:
            msg = "KDEDensity is not fitted — call ``fit`` method first."
            logger.error(msg)
            raise RuntimeError(msg)
        return self._data

    def fit(self, data: pd.DataFrame | Mapping[str, Sequence[float]]) -> KDEDensity:
        """Fit the KDE to data and return self (for chaining).

        Rows containing NaN in any of the KDE variables are dropped.

        Parameters
        ----------
        data :
            DataFrame with columns for every variable in ``var_names``.

        """
        missing = [v for v in self.var_names if v not in data]
        if missing:
            msg = f"Columns not found in data: {missing}"
            logger.error(msg)
            raise ValueError(msg)

        # Builds a 2D (n_rows, n_vars)
        arr = np.column_stack(
            [np.asarray(data[v], dtype=float) for v in self.var_names],
        )

        # Find and remove rows containing NaN
        valid = ~np.any(np.isnan(arr), axis=1)
        if not np.any(valid):
            msg = "No valid (non-NaN) rows after filtering."
            logger.error(msg)
            raise ValueError(msg)
        arr = arr[valid]

        # Set domain of each variable
        self.domain = {
            v: pad_domain(arr[:, i], self.padding) for i, v in enumerate(self.var_names)
        }

        # Apply KDE
        self._kde = KDEMultivariate(
            arr,
            var_type="c" * len(self.var_names),
            bw=self.bw,
        )
        self._data = arr
        self._mixture = TruncatedGaussianMixture(
            centers=arr,
            bandwidths=self.kde.bw,
            log_weights=np.zeros(len(arr)),  # every training point counts equally
            lower=[self.domain[v][0] for v in self.var_names],
            upper=[self.domain[v][1] for v in self.var_names],
        )

        logger.debug("Fitted %dD KDE for %s.", len(self.var_names), self.var_names)
        return self

    def log_pdf(self, values: np.ndarray) -> np.ndarray:
        """Evaluate the normalized log density at values (n, k) for the fitted KDE.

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
        return self.mixture.log_pdf(values)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Generate random samples from the KDE density."""
        return self.mixture.sample(rng, n)

    def conditional(self, **fixed_values: float) -> KDESlice:
        """Fix variables and returns lower-dimensional conditional KDE."""
        # Check KDE was fitted
        mixture = self.mixture

        # Check fixed keys and values
        invalid = [v for v in fixed_values if v not in self.var_names]
        if invalid:
            msg = f"Variables not in this density: {invalid} (vars: {self.var_names})"
            logger.error(msg)
            raise ValueError(msg)
        free = [v for v in self.var_names if v not in fixed_values]
        if not free:
            msg = "All variables are fixed — no free variables remain."
            logger.error(msg)
            raise ValueError(msg)
        # Check that all values provided are within the domain
        for name, value in fixed_values.items():
            low, high = self.domain[name]
            if not (low <= value <= high):
                msg = f"Fixed value for {name} is outside the domain: ({low}, {high})"
                logger.error(msg)
                raise ValueError(msg)

        fixed_cols = [self.var_names.index(v) for v in fixed_values]
        free_cols = [self.var_names.index(v) for v in free]
        bandwidths = mixture.bandwidths
        fixed_point = np.array(list(fixed_values.values()))

        # Measure how well each training point matches the fixed values.
        dist_std = (fixed_point - self.data[:, fixed_cols]) / bandwidths[fixed_cols]
        match_log_weights = -0.5 * np.sum(dist_std**2, axis=1)
        # Constant terms are dropped since the mixture normalizes it later.
        mixture = TruncatedGaussianMixture(
            centers=self.data[:, free_cols],
            bandwidths=bandwidths[free_cols],
            log_weights=match_log_weights,
            lower=[self.domain[v][0] for v in free],
            upper=[self.domain[v][1] for v in free],
        )
        return KDESlice(var_names=free, fixed=dict(fixed_values), mixture=mixture)


class KDESlice(BaseDensity):
    """Conditional density of a Gaussian KDE with some variables fixed.

    Produced by ``KDEDensity.conditional(**fixed)``.
    It is the true conditional p(free | fixed): a mixture of Gaussians, one per
    training point, weighted by how close that point is to the fixed values. It
    is cut to ``domain`` and normalised to integrate to 1 over the free
    variables.
    """

    def __init__(
        self,
        var_names: list[str],
        fixed: dict[str, float],
        mixture: TruncatedGaussianMixture,
    ) -> None:
        """Use ``KDEDensity.conditional`` instead of calling this directly.

        Parameters
        ----------
        var_names : list[str]
            Free variables, in the column order of ``mixture``.
        fixed : dict[str, float]
            Conditioning variables and their values (kept for reference).
        mixture : TruncatedGaussianMixture
            Weighted, cut and normalised mixture over the free variables.

        """
        self.var_names = list(var_names)
        self.fixed = dict(fixed)
        self.domain = {
            v: (float(lo), float(hi))
            for v, lo, hi in zip(var_names, mixture.lower, mixture.upper, strict=True)
        }
        self.mixture = mixture

    def log_pdf(self, values: np.ndarray) -> np.ndarray:
        """Evaluate the normalized log density at values (n, k) for the conditional KDE.

        With n the number of points to evaluate and k the number of dimensions:
            (n, k) -> (n,)
        with columns in the order of ``var_names``.

        It returns ``-inf`` outside domain.

        Parameters
        ----------
        values : np.ndarray - shape(n, k)
            Array (at least 2D) of the points at which to evaluate the log density.

        """
        """Normalised log density at one point; -inf outside ``domain``."""
        values = self.check_input_shape(values)
        return self.mixture.log_pdf(values)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Generate random samples from the KDESlice density."""
        return self.mixture.sample(rng, n)
