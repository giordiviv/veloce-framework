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

    The group of each observation is per-observation data, passed at call
    time and never stored: ``group_ids``, an integer array of the shape of
    ``x`` with values in ``0 .. n_groups - 1``. In a composite, pass it to this
    model only: ``model_kwargs={"offsets": {"group_ids": ids}}``.

    Parameters
    ----------
    n_groups : int
        Number of groups, >= 1.
    name : str, optional
        Model name. Default ``"offsets"``.

    Notes
    -----
    Parameters: ``offset_0, ..., offset_{n_groups-1}``.

    """

    def __init__(self, n_groups: int, name: str = "offsets") -> None:
        """Initialize multiple offsets."""
        self.n_groups = check_positive_int(n_groups, "n_groups", geq=1)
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
        """One-hot design matrix from the ``group_ids`` keyword argument."""
        group_ids = kwargs.get("group_ids")
        if group_ids is None:
            msg = f"{self.name}: group_ids not given. In a composite pass"
            msg += f" model_kwargs={{{self.name!r}: {{'group_ids': ids}}}}."
            logger.error(msg)
            raise ValueError(msg)
        ids = np.asarray(group_ids)
        if ids.shape != np.shape(x):
            msg = f"{self.name}: group_ids shape {ids.shape} does not"
            msg += f" match x shape {np.shape(x)}."
            logger.error(msg)
            raise ValueError(msg)
        valid = ids.size == 0 or (
            ids.dtype.kind in "iu" and ids.min() >= 0 and ids.max() < self.n_groups
        )
        if not valid:
            msg = f"{self.name}: group_ids must be integers in"
            msg += f" [0, {self.n_groups - 1}]."
            logger.error(msg)
            raise ValueError(msg)
        return np.eye(self.n_groups)[ids]  # one-hot
