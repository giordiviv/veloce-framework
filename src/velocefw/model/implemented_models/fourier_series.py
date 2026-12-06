"""Fourier series model implementation.

The models are zero-mean Fourier series, that currently only support a single
variable and are of the form:

f(x) = ... + an * cos(2 * pi * n * x / P) + bn * sin(2 * pi * n * x / P)
"""

import logging
from itertools import batched

import numpy as np

from velocefw.model._validation import check_positive_int
from velocefw.model.abstract_models import LinearModel, PeriodicModel

logger = logging.getLogger(__name__)


class FourierSeries(PeriodicModel, LinearModel):
    """Zero-mean Fourier series.

    With phase ``phi = ((x - E) / P) mod 1``:
    ``f = sum_n a_n cos(2 pi n phi) + b_n sin(2 pi n phi)``.

    The constant term is left out to avoid a degeneracy with ``Constant``.

    Parameters
    ----------
    nharm : int
        Number of harmonics, >= 1.
    period, epoch : float, optional
        Fixed ``P`` and ``E``. If omitted, they are read from the ``P`` / ``E``
        keyword arguments of ``evaluate`` (defaults 1 and 0, i.e. ``x`` is
        already a phase).
    name : str, optional
        Model name. Default ``"FS"``.

    Notes
    -----
    Parameters: ``a1, b1, ..., an, bn``.

    """

    def __init__(
        self,
        nharm: int,
        *,
        period: float = 1.0,
        epoch: float = 0.0,
        name: str = "FS",
    ) -> None:
        """Initialize the Fourier series model."""
        self.nharm = check_positive_int(nharm, "nharm", geq=1)
        super().__init__(period=period, epoch=epoch, name=name)

    @property
    def n_params(self) -> int:
        """Number of parameters."""
        return 2 * self.nharm

    @property
    def param_names(self) -> list[str]:
        """Parameter names."""
        # Alternating a1, b1, a2, b2, ..., an, bn
        return [f"{coef}{i}" for i in range(1, self.nharm + 1) for coef in ("a", "b")]

    def design_matrix(
        self,
        x: float | list | np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        """Design matrix for the FS model."""
        arg = (
            2
            * np.pi
            * self.phase(x, **kwargs)[..., None]
            * np.arange(1, self.nharm + 1)
        )
        basis = np.empty((*arg.shape[:-1], 2 * self.nharm))
        basis[..., 0::2] = np.cos(arg)
        basis[..., 1::2] = np.sin(arg)
        return basis

    def evaluate(
        self,
        theta: list | np.ndarray,
        x: float | list | np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        """Evaluate the model."""
        theta = np.asarray(theta, float).ravel()
        x = np.asarray(x, float)
        # Calculate the phase of x given period and epoch
        # `self.phase` takes care of phase-folding
        phi = self.phase(x=x, **kwargs)

        result = np.zeros_like(x)
        # Batch theta into pairs of (a_n, b_n)
        for n, (a_n, b_n) in enumerate(batched(theta, 2), 1):
            factor = 2 * np.pi * n * phi
            result += a_n * np.cos(factor) + b_n * np.sin(factor)

        return result
