"""Compile a model into a fast callable of the free parameters.

``compile_model`` walks the model tree once and builds nested closures with
precomputed parameter slices, so evaluating the model in a hot loop (an
optimiser or MCMC sampler) does not re-walk the tree. It also builds a
``Parametrization`` from ``fixed`` and ``shared``, so the returned
``CompiledModel`` takes only the free parameters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ._tree import EvaluateCallable, build_tree_fn
from .parametrization import Parametrization

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .base import BaseModel
    from .layout import TreeLayout


logger = logging.getLogger(__name__)


def compile_model(
    model: BaseModel,
    *,
    fixed: Mapping[int, float] | None = None,
    shared: Sequence[Sequence[int]] = (),
) -> CompiledModel:
    """Compile a model, optionally fixing or tying some of its parameters.

    Parameters
    ----------
    model : BaseModel
        Model to compile (leaf or composite).
    fixed : Mapping[int, float] | None, optional
        Full index → value of parameters held constant. Use
        ``model.layout.get_index(name)`` to find an index by name.
    shared : Sequence[Sequence[int]], optional
        Groups of full indices that share one free parameter, e.g.
        ``[[0, 2], [1, 3, 4]]``.

    Returns
    -------
    CompiledModel
        Callable as ``compiled(theta_free, x=x, model_kwargs=None)``.

    Raises
    ------
    ValueError
        When the model interface is inconsistent (see
        ``BaseModel.validate_interface``) or the indices in ``fixed`` and
        ``shared`` are invalid (see ``Parametrization.build``).

    Examples
    --------
    >>> model = Constant(name="vgamma") + FourierSeries(nharm=1)
    >>> cm = compile_model(model, fixed={model.layout.get_index("c"): 0.0})
    >>> cm.param_names_free
    ['a1', 'b1']

    """
    layout = model.layout
    parametrization = Parametrization.build(layout.n_params, fixed=fixed, shared=shared)
    return CompiledModel(model, layout, parametrization, build_tree_fn(model, layout))


@dataclass
class CompiledModel:
    """Model compiled for fast evaluation of the free parameters.

    Created by ``compile_model``.
    Call it as ``compiled(theta_free, x=x, model_kwargs={key: {...}})``.

    It can be pickled: the closure is dropped when pickling and rebuilt when
    un-pickling.

    Attributes
    ----------
    model : BaseModel
        The original model.
    layout : TreeLayout
        Layout of the full parameter vector.
    parametrization : Parametrization
        Mapping from free to full parameters.
    fn_full : EvaluateCallable
        Compiled function of the *full* parameter vector.

    """

    model: BaseModel
    layout: TreeLayout
    parametrization: Parametrization
    fn_full: EvaluateCallable

    @property
    def n_params_free(self) -> int:
        """Number of free parameters in the model."""
        return self.parametrization.free_ndim

    @property
    def n_params(self) -> int:
        """Number of parameters in the full global theta vector."""
        return self.parametrization.full_ndim

    @property
    def param_names(self) -> list[str]:
        """Names of the free parameters, in the order of ``theta_free``.

        A group of tied parameters is named after its first member; fixed
        parameters are left out.
        """
        return self.layout.names

    @property
    def param_names_free(self) -> list[str]:
        """Names of the free parameters in the model."""
        mask = self.parametrization.mask_free
        return np.array(self.layout.names)[mask].tolist()

    def free_index(self, name: str) -> int:
        """Position of parameter ``name`` in ``theta_free``."""
        i = int(self.parametrization.full_to_free[self.layout.get_index(name)])
        if i < 0:
            msg = f"Parameter {name!r} is fixed and has no free index."
            logger.error(msg)
            raise KeyError(msg)
        return i

    def __getstate__(self) -> dict:
        """Return the state without the closure (fn_full), which cannot be pickled."""
        state = self.__dict__.copy()
        del state["fn_full"]
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore the state and recompile the closure from ``model`` and ``layout``."""
        self.__dict__.update(state)
        self.fn_full = build_tree_fn(self.model, self.layout)

    def __call__(
        self,
        theta_free: list | np.ndarray,
        *,
        x: float | list | np.ndarray,
        model_kwargs: Mapping[str, Mapping[str, object]] | None = None,
    ) -> np.ndarray:
        """Evaluate the model for free parameters ``theta_free`` and input ``x``.

        Parameters
        ----------
        theta_free : list | np.ndarray
            Free parameters, of length ``n_params_free``.
        x : float | list | np.ndarray
            Input values at which to evaluate the model (keyword-only).
        model_kwargs : Mapping[str, Mapping[str, object]] | None, optional
            Per-observation inputs, per model: leaf key (see
            ``layout.model_names()``) -> keyword arguments of that leaf, e.g.
            ``{"offsets": {"group_ids": ids}}``. Each leaf receives only its own.

        Returns
        -------
        np.ndarray
            Model values, with the shape of ``x``.

        Raises
        ------
        ValueError
            When ``theta_free`` does not have ``n_params_free`` values.
        KeyError, TypeError
            When ``model_kwargs`` is invalid (see
            ``TreeLayout.check_model_kwargs``).

        """
        theta_free = np.asarray(theta_free, float).ravel()
        theta_full = self.parametrization.expand(theta_free)
        x_use = np.asarray(x, float)
        checked = self.layout.check_model_kwargs(
            {} if model_kwargs is None else model_kwargs,
        )
        return np.asarray(self.fn_full(theta_full, x_use, checked))
