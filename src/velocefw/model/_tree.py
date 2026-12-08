"""Evaluation function of a model tree, shared by models and compiled models.

This module only imports ``base`` for type checking, so both ``base`` (to
evaluate a ``CompoundModel``) and ``compile`` (to build a ``CompiledModel``) can
import it at module level without an import cycle.
"""

from __future__ import annotations

import logging
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

    from .base import BaseModel, CompoundModel
    from .layout import TreeLayout

logger = logging.getLogger(__name__)

_NO_KWARGS: Mapping[str, object] = MappingProxyType({})  # shared read-only empty dict


class EvaluateCallable(Protocol):
    """Protocol for the function returned by ``build_tree_fn``."""

    def __call__(
        self,
        theta_full: np.ndarray,
        x: np.ndarray,
        model_kwargs: Mapping[str, Mapping[str, object]],
    ) -> np.ndarray:
        """Evaluate the whole tree.

        Parameters
        ----------
        theta_full : np.ndarray
            The full global theta vector, which is the concatenation of all
            leaf parameters.
        x : np.ndarray
            The input values at which to evaluate the model.
        model_kwargs : Mapping[str, Mapping[str, object]]
            Leaf key -> keyword arguments of that leaf. Each leaf receives only
            its own entry (none if absent).

        Returns
        -------
        np.ndarray
            Model predictions for the corresponding inputs.

        """
        ...


def build_tree_fn(model: BaseModel, layout: TreeLayout) -> EvaluateCallable:
    """Build the evaluation function of ``model`` from its tree layout.

    Each leaf reads its slice of ``theta_full`` from ``layout``; the leaves are
    consumed in order and checked against the tree, so the walk and the layout
    cannot drift apart. The returned function takes
    ``(theta_full, x, model_kwargs)``: composites pass ``model_kwargs`` down
    unchanged and each leaf unpacks only ``model_kwargs[leaf.key]``.

    Raises
    ------
    RuntimeError
        When the tree and ``layout`` do not visit the same leaves in the same
        order.

    """
    leaves = iter(layout.leaves)

    def build(node: BaseModel) -> EvaluateCallable:
        """Recursively turn the model expression tree into a single function."""
        if node.children:
            fns = tuple(build(c) for c in node.children)
            combine = cast("CompoundModel", node).combine

            def fn(
                theta_full: np.ndarray,
                x: np.ndarray,
                model_kwargs: Mapping[str, Mapping[str, object]],
            ) -> np.ndarray:
                return combine(*(f(theta_full, x, model_kwargs) for f in fns))

            return fn

        leaf = next(leaves)
        if leaf.model is not node:
            msg = f"Layout leaf {leaf.key!r} does not match model {node.name!r}."
            logger.error(msg)
            raise RuntimeError(msg)

        span, evaluate, key = leaf.span, node.evaluate, leaf.key

        def fn(
            theta_full: np.ndarray,
            x: np.ndarray,
            model_kwargs: Mapping[str, Mapping[str, object]],
        ) -> np.ndarray:
            # each leaf receives only its own keyword arguments
            return evaluate(theta_full[span], x, **model_kwargs.get(key, _NO_KWARGS))

        return fn

    fn_full = build(model)
    if next(leaves, None) is not None:
        msg = "Layout has leaves that the model tree did not visit."
        logger.error(msg)
        raise RuntimeError(msg)

    return fn_full
