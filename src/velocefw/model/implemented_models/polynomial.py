"""Implementation of a polynomial model."""

import logging

import numpy as np

from velocefw.model._validation import check_positive_int, check_real
from velocefw.model.abstract_models import LinearModel

logger = logging.getLogger(__name__)


class PolynomialBasis(LinearModel):
    """Zero-mean polynomial.

    Expression:
    ``f(x) = a1 u + a2 u**2 + ... + an u**n``, with ``u = (x - x0) / scale``.

    The constant term is left out to avoid a degeneracy with ``Constant``.

    Parameters
    ----------
    degree : int
        Highest power, >= 1.
    x0, scale : float, optional
        Centre and scale of ``x``. Use them for time-like ``x`` (e.g. JD),
        otherwise the powers overflow the conditioning. Defaults 0 and 1.
    name : str, optional
        Model name. Default ``"poly"``.

    Notes
    -----
    Parameters: ``a1, ..., an``.

    """

    def __init__(
        self,
        degree: int,
        *,
        x0: float = 0.0,
        scale: float = 1.0,
        name: str = "poly",
    ) -> None:
        """Initialize the polynomial basis model."""
        self.degree = check_positive_int(degree, "degree", geq=1)
        self.x0 = check_real(x0, "x0")
        self.scale = check_real(scale, "scale", positive=True)
        super().__init__(name=name)

    @property
    def n_params(self) -> int:
        """Number of parameters."""
        return self.degree

    @property
    def param_names(self) -> list[str]:
        """Parameter names."""
        return [f"a{i}" for i in range(1, self.degree + 1)]

    def _u(self, x: float | list | np.ndarray) -> np.ndarray:
        """Calculate the mean-subtracted and scaled variable."""
        return (np.asarray(x, float) - self.x0) / self.scale

    def design_matrix(
        self,
        x: float | list | np.ndarray,
        **kwargs: object,  # noqa: ARG002
    ) -> np.ndarray:
        """Design matrix for polynomials."""
        return self._u(x)[..., None] ** np.arange(1, self.degree + 1)

    def evaluate(
        self,
        theta: list | np.ndarray,
        x: float | list | np.ndarray,
        **kwargs: object,  # noqa: ARG002
    ) -> np.ndarray:
        """Evaluate the model.

        Parameters
        ----------
        theta : list | np.ndarray
            The parameters of the model, which are the coefficients of the
            polynomial terms.
        x : float | list | np.ndarray
            The input values at which to evaluate the model.
        **kwargs : object
            Additional keyword arguments that may be needed for evaluation (not
            used in this model).

        Returns
        -------
        np.ndarray
            The model predictions for the corresponding inputs.

        """
        theta = np.asarray(theta, float).ravel()
        if theta.size != self.degree:
            msg = f"{self.name} expected {self.degree} params, got {theta.size}."
            logger.error(msg)
            raise ValueError(msg)
        u = self._u(x)
        out = np.zeros_like(u)
        for c in theta[::-1]:  # Horner: ((a_n u + a_{n-1}) u + ... + a_1) u
            out += c  # in place, so a scalar x still returns an ndarray
            out *= u
        return out
