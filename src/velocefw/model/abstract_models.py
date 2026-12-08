"""Abstract leaf models: linear in theta, or defined on the phase of a period."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from ._validation import check_real
from .base import BaseModel

if TYPE_CHECKING:
    from collections.abc import Callable


def calculate_phase(
    x: float | list | np.ndarray,
    period: float,
    epoch: float,
) -> np.ndarray:
    """Phase of ``x`` in [0, 1): ``((x - epoch) / period) mod 1``."""
    return np.remainder((np.asarray(x, float) - epoch) / period, 1.0)


class LinearModel(BaseModel):
    """Leaf model linear in its parameters: ``f(x) = design_matrix(x) @ theta``.

    Subclasses implement ``n_params``, ``param_names`` and ``design_matrix``.
    They may override ``evaluate`` with a faster direct formula; it must give
    the same result.
    """

    @abstractmethod
    def design_matrix(self, x: np.ndarray, **kwargs: object) -> np.ndarray:
        """Basis functions at ``x``, of shape ``(*x.shape, n_params)``."""

    def evaluate(
        self,
        theta: list | np.ndarray,
        x: float | list | np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        """Evaluate linear model via matrix multiplication."""
        theta = np.asarray(theta, float).ravel()
        # matrix-multiplication raises a ValueError if len(theta) != n_params
        return np.asarray(self.design_matrix(np.asarray(x, float), **kwargs) @ theta)

    def prepare(
        self,
        x: np.ndarray,
        **kwargs: object,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Pre-compute the design matrix for fixed ``x``.

        Returns ``theta -> B @ theta``.
        """
        basis = self.design_matrix(np.asarray(x, float), **kwargs)
        return lambda theta: basis @ theta


class PeriodicModel(BaseModel):
    """Abstract model for periodic models.

    Leaf model defined on the phase: implement ``n_params`` and
    ``evaluate_phase(theta, phase, **kwargs)``.

    ``period`` and ``epoch`` are configuration of the model instance, set at
    construction. They are never read from call-time keyword arguments, so two
    periodic components in one expression (e.g. pulsation and orbit) each keep
    their own period. To fit the period, make it a parameter instead.
    """

    def __init__(
        self,
        *,
        period: float = 1.0,
        epoch: float = 0.0,
        name: str | None = None,
    ) -> None:
        """Initialize a periodic model with `period` and `epoch`."""
        self.period = check_real(period, "Period P", positive=True)
        self.epoch = check_real(epoch, "Epoch E")
        super().__init__(name=name)

    def calc_phase(self, x: float | list | np.ndarray) -> np.ndarray:
        """Phase in [0, 1) of ``x``, with the model's ``period`` and ``epoch``."""
        return calculate_phase(x, self.period, self.epoch)

    def evaluate(
        self,
        theta: list | np.ndarray,
        x: float | list | np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        """Evaluate periodic model by calling `evaluate_phase`."""
        theta = np.asarray(theta, float).ravel()
        return np.asarray(self.evaluate_phase(theta, self.calc_phase(x), **kwargs))

    @abstractmethod
    def evaluate_phase(
        self,
        theta: np.ndarray,
        phase: np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        """Model value at ``phase`` (in [0, 1))."""
