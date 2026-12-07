"""Constant model.

It can be used to represent a constant term in a model expression, which can be
useful for modeling offsets or baseline levels in data. The model has a single
parameter, which is the constant value. The evaluate method simply returns this
constant value for any input. This model can be combined with other models to
create more complex expressions, and the constant term can be easily fitted to
data to account for any baseline offset.
"""

import logging

import numpy as np

from velocefw.model._validation import check_positive_int
from velocefw.model.abstract_models import LinearModel

logger = logging.getLogger(__name__)


class Constant(LinearModel):
    """Constant offset, ``f(x) = c``.

    Parameters
    ----------
    name : str, optional
        Model name. Default ``"constant"``.

    Notes
    -----
    Parameters: ``c``.

    """

    def __init__(self, name: str = "constant") -> None:
        """Initialize the constant model."""
        super().__init__(name=name)

    @property
    def n_params(self) -> int:
        """Number of parameters."""
        return 1

    @property
    def param_names(self) -> list[str]:
        """Parameter names."""
        return ["c"]

    def design_matrix(
        self,
        x: float | list | np.ndarray,
        **kwargs: object,  # noqa: ARG002
    ) -> np.ndarray:
        """Create the design matrix (diagonal ones)."""
        return np.ones((*np.shape(x), 1))

    def evaluate(
        self,
        theta: list | np.ndarray,
        x: float | list | np.ndarray,
        **kwargs: object,  # noqa: ARG002
    ) -> np.ndarray:
        """Evaluate the model."""
        (c,) = np.asarray(theta, float).ravel()
        return np.full(np.shape(x), c)


class GroupOffsets(LinearModel):
    """One constant offset per group (instrument, campaign...) of observations.

    Group IDs must be specified as numbers from 0 to #offsets-1.
    """

    def __init__(self, n_groups: int, name: str = "offsets") -> None:
        """Initialize multiple offsets."""
        self.n_groups = check_positive_int(n_groups, "n_groups")
        super().__init__(name=name)

    @property
    def n_params(self) -> int:
        """Number of offsets."""
        return self.n_groups

    @property
    def param_names(self) -> list[str]:
        """Offsets names."""
        return [f"offset_{i}" for i in range(self.n_groups)]

    def design_matrix(
        self,
        x: float | list | np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        """Design matrix based on ``group_ids``."""
        x_array = np.asarray(x, dtype=float)

        group_ids = kwargs.get("group_ids")
        if group_ids is None:
            msg = "group_ids not present in kwargs."
            logger.error(msg)
            raise ValueError(msg)
        group_ids = np.asarray(group_ids, dtype=int)
        if max(group_ids) > self.n_groups:
            msg = f"{self.name}: group_ids values (max={np.max(group_ids)})"
            msg += f"exceed n_groups ({self.n_groups})"
            logger.error(msg)
            raise ValueError(msg)
        if group_ids.shape != np.shape(x_array):
            msg = f"{self.name}: group_ids shape {group_ids.shape} does not"
            msg = f" match x shape {np.shape(x)}."
            logger.error(msg)
            raise ValueError(msg)
        return np.eye(self.n_groups)[group_ids]  # one-hot
