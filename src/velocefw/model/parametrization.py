"""Map the free parameters of a fit to the full theta vector of a model.

A ``Parametrization`` stores, for every full parameter, which free parameter
feeds it (or that it is held fixed). ``expand`` then turns a free vector into
the full vector, which is what models and compiled models evaluate. It is
normally created by ``compile_model(model, fixed=..., shared=...)`` through
``Parametrization.build``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence

logger = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class Parametrization:
    """Mapping from the free parameter vector to the full one.

    ``expand(theta_free)`` returns ``theta_full`` with
    ``theta_full[i] = theta_free[full_to_free[i]]`` for free entries and
    ``theta_full[i] = fixed_values[i]`` for fixed ones (``full_to_free[i] == -1``).
    Several full entries pointing to the same free index are tied together.

    Parameters
    ----------
    full_to_free : np.ndarray
        Integer array, one entry per full parameter: the index of the free
        parameter that feeds it, or ``-1`` if it is fixed. Free indices must
        cover ``0, ..., free_ndim - 1`` with no gaps.
    fixed_values : np.ndarray
        Float array of the same length. Values of the fixed entries; the other
        entries are ignored (``nan`` by convention).

    Raises
    ------
    ValueError
        When the arrays are not 1-D with equal length, or when the free indices
        have gaps.

    Examples
    --------
    >>> p = Parametrization.build(4, fixed={1: 9.0}, shared=[[0, 3]])
    >>> p.free_ndim
    2
    >>> p.expand([1.0, 2.0])
    array([1., 9., 2., 1.])

    """

    full_to_free: np.ndarray  # int, one entry per full parameter, -1 if fixed
    fixed_values: np.ndarray  # float, used where full_to_free == -1 (nan elsewhere)
    _free: np.ndarray = field(init=False, repr=False)
    _free_index: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate arrays and pre-compute the free-index lookup used by ``expand``."""
        f = np.asarray(self.full_to_free, dtype=int)
        values = np.asarray(self.fixed_values, dtype=float)

        if f.ndim != 1 or values.shape != f.shape:
            msg = "full_to_free and fixed_values must be 1-D arrays of equal length."
            logger.error(msg)
            raise ValueError(msg)

        free = f[f >= 0]
        if free.size and set(np.unique(free)) != set(range(free.max() + 1)):
            msg = "Free indices must be 0 -> free_ndim-1 with no gaps."
            logger.error(msg)
            raise ValueError(msg)

        object.__setattr__(self, "full_to_free", f)
        object.__setattr__(self, "fixed_values", values)
        object.__setattr__(self, "_free", f >= 0)  # precomputed for expand
        object.__setattr__(self, "_free_index", f[f >= 0])

    @classmethod
    def build(
        cls,
        full_ndim: int,
        *,
        fixed: Mapping[int, float] | None = None,
        shared: Sequence[Sequence[int]] | Generator[list[int]] = (),
    ) -> Parametrization:
        """Build a parametrization from fixed values and groups of tied parameters.

        Parameters
        ----------
        full_ndim : int
            Number of parameters in the full vector (``model.n_params``).
        fixed : Mapping[int, float] | None, optional
            Full index → value of the parameters held constant.
        shared : Sequence[Sequence[int]] | Generator[list[int]], optional
            Groups of full indices that share one free parameter, e.g.
            ``[[0, 2], [1, 3, 4]]``. Overlapping groups are merged.

        Returns
        -------
        Parametrization
            Free parameters are numbered in order of their first full index,
            so ``np.array(names)[mask_free]`` lists them in free order. With no
            ``fixed`` and no ``shared``, this is the identity.

        Raises
        ------
        ValueError
            When an index is outside ``[0, full_ndim)``, or when an index is
            both fixed and shared.

        """
        fixed = dict(fixed or {})
        groups = [list(g) for g in shared]

        # Check that input indices do not exceed possible values
        for i in [*fixed, *(i for g in groups for i in g)]:
            if not 0 <= i < full_ndim:
                msg = f"Index {i} out of range for {full_ndim} parameters"
                logger.error(msg)
                raise ValueError(msg)

        rep = list(range(full_ndim))  # representative of each index
        # Make all members of a shared group have the same index (min value among them)
        for g in groups:  # (union-find not needed: merge groups)
            roots = {rep[i] for i in g}
            target = min(roots)
            rep = [target if r in roots else r for r in rep]

        # A fixed parameter cannot also be tied to other parameters
        fixed_and_shared = sorted(set(fixed) & {i for g in groups for i in g})
        if fixed_and_shared:
            msg = f"Indices {fixed_and_shared} are both fixed and shared."
            logger.error(msg)
            raise ValueError(msg)

        # Create the full->free indices
        full_to_free = np.full(full_ndim, -1)
        order: dict[int, int] = {}
        for i in range(full_ndim):
            if i not in fixed:
                full_to_free[i] = order.setdefault(rep[i], len(order))

        # Create array of values for fixed terms and nan otherwise
        values = np.full(full_ndim, np.nan)
        for i, v in fixed.items():
            values[i] = v

        return cls(full_to_free, values)

    @property
    def full_ndim(self) -> int:
        """Number of parameters in the full theta vector."""
        return self.full_to_free.size

    @property
    def free_ndim(self) -> int:
        """Number of free parameters (length of ``theta_free``)."""
        return int(self.full_to_free.max(initial=-1)) + 1

    @property
    def fixed(self) -> dict[int, float]:
        """Fixed parameters as ``{full_index: value}``."""
        indices = np.flatnonzero(self.full_to_free < 0)
        return {int(i): float(self.fixed_values[i]) for i in indices}

    @property
    def shared(self) -> tuple[tuple[int, ...], ...]:
        """Groups of full indices tied to the same free parameter (size >= 2)."""
        groups: dict[int, list[int]] = {}
        for full_index, free_index in enumerate(self.full_to_free):
            if free_index >= 0:
                groups.setdefault(int(free_index), []).append(full_index)
        return tuple(tuple(g) for g in groups.values() if len(g) > 1)

    @property
    def mask_free(self) -> np.ndarray:
        """Boolean mask over the full vector that identifies free parameters.

        True at the first index of each free parameter.
        Selecting the full names with it gives one name per free parameter, in
        free order (see ``CompiledModel.param_names_free``).
        """
        _, first = np.unique(self.full_to_free, return_index=True)
        mask = np.zeros(self.full_ndim, bool)
        mask[first] = True
        return mask & self._free

    def expand(self, theta_free: np.ndarray | list) -> np.ndarray:
        """Expand a free parameter vector into the full parameter vector.

        Parameters
        ----------
        theta_free : np.ndarray
            Free parameters, of length ``free_ndim``.

        Returns
        -------
        np.ndarray
            Full parameter vector, of length ``full_ndim``: tied entries
            repeat their free value and fixed entries hold their fixed value.

        Raises
        ------
        ValueError
            When ``theta_free`` does not have ``free_ndim`` values.

        """
        theta_free = np.asarray(theta_free, float).ravel()
        if theta_free.size != self.free_ndim:
            msg = f"Expected free theta of len {self.free_ndim}, got {theta_free.size}"
            logger.error(msg)
            raise ValueError(msg)

        out = self.fixed_values.copy()
        out[self._free] = theta_free[self._free_index]
        return out

    def __repr__(self) -> str:
        """Printable representation of the Parametrization."""
        return (
            f"Parametrization(full_ndim={self.full_ndim}, free_ndim={self.free_ndim}, "
            f"fixed={self.fixed}, shared={self.shared})"
        )
