"""Parameter layout of a model tree.

iter_leaf_models defines theta order (depth-first, left to right).
TreeLayout stores one Leaf (contiguous block) per leaf model and derives the
global names.
A leaf's names are prefixed with its key (model or model[k] when repeated) if
the key is repeated or any of its names occurs in another leaf.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .base import BaseModel

logger = logging.getLogger(__name__)


def iter_leaf_models(model: BaseModel) -> Iterator[BaseModel]:
    """Yield the leaf models of ``model``, in parameter order.

    The tree is walked depth-first, children from left to right; a model
    without ``children`` is a leaf. Parameter-free leaves such as
    ``FixedConstant`` are included. This order defines the full parameter
    vector.

    Parameters
    ----------
    model : BaseModel
        Leaf or composite model.

    Yields
    ------
    BaseModel
        Each leaf model, once per occurrence (a model used twice is yielded
        twice).

    """
    if model.children:
        for c in model.children:
            yield from iter_leaf_models(c)
    else:
        yield model


@dataclass(frozen=True, eq=False)
class Leaf:
    """Contiguous block of the full parameter vector owned by one leaf model.

    Attributes
    ----------
    model : BaseModel
        The leaf model.
    key : str
        Unique label in the layout: the model name, or ``"name[k]"`` when the
        name occurs more than once (``k`` counts occurrences in parameter order).
    start : int
        Index of the leaf's first parameter in the full vector.
    local_names : tuple[str, ...]
        The leaf's own ``param_names``.

    """

    model: BaseModel = field(repr=False)
    key: str  # ex: "poly", or "poly[k]" when name repeats
    start: int
    local_names: tuple[str, ...]

    @property
    def span(self) -> slice:
        """Slice of the parameters of this model in the complete model."""
        return slice(self.start, self.start + len(self.local_names))


@dataclass(frozen=True, eq=False)
class TreeLayout:
    """Layout of the full parameter vector of a model tree.

    Build it with ``TreeLayout.from_model(model)`` (or ``model.layout``).

    Global names: all parameters of a leaf are written ``"<key>.<local>"`` when
    its key is repeated (``poly[0].a1``) or when any of its local names also
    appears in another leaf (``p.a1``, ``q.a1``); otherwise the bare local
    names are kept. Because keys contain no ``"."``, ``"["`` or ``"]"`` and
    local names contain no ``"."``, the global names are always unique.

    Attributes
    ----------
    leaves : tuple[Leaf, ...]
        One block per leaf model, in parameter order.
    names : list[str]
        Global parameter names, in parameter order.
    name_to_index : dict[str, int]
        Global name → index in the full vector.

    """

    leaves: tuple[Leaf, ...]
    names: list[str] = field(init=False)
    name_to_index: dict[str, int] = field(init=False, repr=False)
    _by_key: dict[str, Leaf] = field(init=False, repr=False)

    @classmethod
    def from_model(cls, model: BaseModel) -> TreeLayout:
        """Build the layout of ``model``.

        Every leaf is checked with ``validate_interface``. Leaves sharing a
        name get the keys ``"name[0]"``, ``"name[1]"``, ... in parameter order.

        Parameters
        ----------
        model : BaseModel
            Leaf or composite model.

        Returns
        -------
        TreeLayout
            The layout.

        Raises
        ------
        TypeError, ValueError
            When a leaf has an inconsistent interface or an invalid name
            (see ``BaseModel.validate_interface``).

        """
        models = list(iter_leaf_models(model))
        for m in models:
            m.validate_interface()

        name_counts = Counter(m.name for m in models)
        seen: Counter[str] = Counter()
        leaves, start = [], 0
        for m in models:
            key = f"{m.name}[{seen[m.name]}]" if name_counts[m.name] > 1 else m.name
            seen[m.name] += 1
            leaves.append(Leaf(m, key, start, tuple(m.param_names)))
            start += m.n_params
        return cls(tuple(leaves))

    def __post_init__(self) -> None:
        """Derive the global names, ``name_to_index`` and the key lookup."""
        counts = Counter(n for leaf in self.leaves for n in leaf.local_names)
        names = []
        for leaf in self.leaves:
            any_repeated_name = any(counts[n] > 1 for n in leaf.local_names)
            prefix = leaf.key != leaf.model.name or any_repeated_name
            names += [f"{leaf.key}.{n}" if prefix else n for n in leaf.local_names]

        object.__setattr__(self, "names", names)
        object.__setattr__(self, "name_to_index", {n: i for i, n in enumerate(names)})
        object.__setattr__(self, "_by_key", {leaf.key: leaf for leaf in self.leaves})

    @property
    def n_params(self) -> int:
        """Total number of parameters in the full vector."""
        return self.leaves[-1].span.stop if self.leaves else 0

    def model_names(self) -> list[str]:
        """Keys of the leaves, in parameter order.

        Valid inputs to ``mask`` and ``leaf``.
        """
        return list(self._by_key)

    def check_model_kwargs(
        self,
        model_kwargs: object,
    ) -> Mapping[str, Mapping[str, object]]:
        """Check that ``model_kwargs`` maps leaf keys to keyword-argument mappings.

        Parameters
        ----------
        model_kwargs : object
            Expected ``Mapping[str, Mapping[str, object]]``: leaf key (see
            ``model_names``) -> keyword arguments of that leaf, e.g.
            ``{"offsets": {"group_ids": ids}}``.

        Returns
        -------
        Mapping[str, Mapping[str, object]]
            ``model_kwargs`` itself, now known to have that type (use the
            returned value so type checkers see the narrowed type).

        Raises
        ------
        TypeError
            When ``model_kwargs`` or one of its values is not a mapping.
        KeyError
            When a key is not the key of a leaf of this layout.

        """
        # Check it is a mapping
        if not isinstance(model_kwargs, Mapping):
            msg = "model_kwargs must be a mapping {model key: {name: value}},"
            msg += f" got {type(model_kwargs).__name__}."
            logger.error(msg)
            raise TypeError(msg)
        # Check for unknown inputted keys
        unknown = [k for k in model_kwargs if k not in self._by_key]
        if unknown:
            msg = f"model_kwargs given for unknown models {unknown}."
            msg += f" Available: {self.model_names()}."
            logger.error(msg)
            raise KeyError(msg)
        # Check that each key reports a mapping
        not_mappings = [
            k for k, v in model_kwargs.items() if not isinstance(v, Mapping)
        ]
        if not_mappings:
            msg = "model_kwargs values must be mappings {name: value};"
            msg += f" not the case for {not_mappings}."
            logger.error(msg)
            raise TypeError(msg)
        return cast("Mapping[str, Mapping[str, object]]", model_kwargs)

    def leaf(self, key: str) -> Leaf:
        """Return the leaf with the given key.

        Raises
        ------
        KeyError
            When no leaf has this key.

        """
        try:
            return self._by_key[key]
        except KeyError:
            msg = f"Model {key!r} not in layout. Available {self.model_names()}."
            logger.error(msg)  # noqa: TRY400
            raise KeyError(msg) from None

    def mask(self, key: str) -> np.ndarray:
        """Boolean mask for the parameters of a given model name (``key``).

        Parameters
        ----------
        key : str
            The name of the model for which to create the mask. This should be
            one of the unique model names returned by the ``self.model_names``
            method.

        Returns
        -------
        np.ndarray
            A boolean array of length ``self.n_params``. True for the indices
            of the specified ``key`` model/leaf, False otherwise. This allows
            for easy selection of the parameters associated with a particular
            model when working with the full parameter vector.

        """
        mask = np.zeros(self.n_params, dtype=bool)
        mask[self.leaf(key).span] = True
        return mask

    def get_index(self, name: str) -> int:
        """Index of a parameter in the full vector.

        Parameters
        ----------
        name : str
            A global name from ``names``, or the qualified form
            ``"<key>.<local>"``, which is accepted even when the displayed name
            is bare. The qualified form does not change when other models are
            added to the expression.

        Returns
        -------
        int
            Index in the full parameter vector.

        Raises
        ------
        KeyError
            When the name matches no parameter.

        """
        if name in self.name_to_index:
            return self.name_to_index[name]
        key, _, local = name.partition(".")
        leaf = self._by_key.get(key)
        if leaf is None or local not in leaf.local_names:
            msg = f"Parameter {name!r} not in layout. Available: {self.names}."
            logger.error(msg)
            raise KeyError(msg)
        return leaf.start + leaf.local_names.index(local)
