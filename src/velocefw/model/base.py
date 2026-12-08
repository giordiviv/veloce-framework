"""Base classes and utilities for model definition and composition.

BaseModel defines the model interface (n_params, param_names, evaluate) and
the algebraic operators. Leaf models implement evaluate; composite models are
CompoundModel instances that combine the outputs of their children with a function
(np.add, np.exp, …). Scalars in expressions become FixedConstant. The parameter
layout of a model is built by velocefw.model.layout.TreeLayout.
"""

from __future__ import annotations

import inspect
import logging
import numbers
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from ._tree import build_tree_fn
from .layout import TreeLayout

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

_POSITIONAL_KINDS = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)

_RESERVED_MODEL_CHARS = frozenset(".[]")


# Utility functions for BaseModel -----------------------------------------------------
def _defining_class(cls: type, attr: str) -> type:
    """Return the class in ``cls.__mro__`` whose body defines ``attr``."""
    for klass in cls.__mro__:
        if attr in klass.__dict__:
            return klass
    msg = f"{cls.__name__} has no attribute {attr!r}."
    logger.error(msg)
    raise AttributeError(msg)


def _is_abstract(cls: type, attr: str) -> bool:
    """Whether ``attr`` resolves to an abstract method or property on ``cls``.

    Reads ``__isabstractmethod__`` directly (not ``__abstractmethods__``)
    """
    return bool(getattr(getattr(cls, attr, None), "__isabstractmethod__", False))


def _is_concrete(cls: type) -> bool:
    """Whether ``cls`` implements both ``evaluate`` and ``n_params``."""
    return not (_is_abstract(cls, "evaluate") or _is_abstract(cls, "n_params"))


def _check_evaluate_signature(cls: type) -> None:
    """Check that ``cls.evaluate`` accepts ``(self, theta, x, **kwargs)``.

    Raises
    ------
    TypeError
        When ``evaluate`` cannot be called positionally with ``theta`` and
        ``x``, or does not accept ``**kwargs``.

    """
    sig = inspect.signature(cls.evaluate)
    params = list(sig.parameters.values())
    # Boolean if *args is used
    has_var_positional = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
    n_positional = sum(p.kind in _POSITIONAL_KINDS for p in params)
    if n_positional < 3 and not has_var_positional:  # noqa: PLR2004 (self, theta, x)
        # Not enough arguments and no *args to absorb them
        msg = f"{cls.__name__}.evaluate must accept (self, theta, x, **kwargs);"
        msg += f" got {sig}."
        logger.error(msg)
        raise TypeError(msg)

    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        # No **kwargs (kwargs needs to be accepted and in case ignored if not used)
        msg = f"{cls.__name__}.evaluate must accept **kwargs; got {sig}."
        logger.error(msg)
        raise TypeError(msg)


def _check_override_pair(cls: type, attr: str, companion: str) -> None:
    """Forbid overriding ``attr`` below a concrete class that owns ``companion``.

    Example: a subclass of ``PolynomialBasis`` that redefines ``evaluate`` but
    inherits ``n_params`` would silently keep the parent's parameter count.
    This is done to avoid forgetting to update both ``attr`` and incurring in
    issues later when applying the model.
    Inheriting ``companion`` from an *abstract* base is allowed, since there is
    no concrete pairing to break.

    Raises
    ------
    TypeError
        When ``attr`` is defined in a strict subclass of the concrete class
        that defines ``companion``.

    """
    owner = _defining_class(cls, attr)
    companion_owner = _defining_class(cls, companion)
    if (
        owner is not companion_owner
        and issubclass(owner, companion_owner)
        and _is_concrete(companion_owner)
    ):
        msg = f"{cls.__name__} overrides {attr!r} (in {owner.__name__}) but"
        msg += f" inherits {companion!r} from {companion_owner.__name__}."
        msg += f" Define {companion!r} as well (delegate to super() if it is"
        msg += " unchanged)."
        logger.error(msg)
        raise TypeError(msg)


def _wrap_scalar(obj: float | np.number | BaseModel) -> BaseModel:
    """Return a ``BaseModel`` instance representing the input object.

    Create a ``BaseModel`` model from a scalar value, or return the input
    if it's already a `BaseModel`.

    Parameters
    ----------
    obj : float | np.number | BaseModel
        The object to convert into a ``BaseModel``. If it's a scalar (float or
        numpy.number), it will be wrapped in a ``FixedConstant`` model. If it's
        already a `BaseModel`, it will be returned as is.

    Returns
    -------
    BaseModel
        The wrapped ``BaseModel`` instance.

    Raises
    ------
    TypeError
        When the input object is not a scalar value or a ``BaseModel``.

    """
    if isinstance(obj, BaseModel):
        return obj
    if isinstance(obj, (int, float, np.number)):
        return FixedConstant(value=float(obj))
    msg = f"Cannot convert object of type {type(obj)} into a BaseModel"
    logger.error(msg)
    raise TypeError(msg)


# BaseModel ---------------------------------------------------------------------------
class BaseModel(ABC):
    """Abstract base class for all models.

    A model is stateless: it never stores parameter values. It only knows how
    many parameters it has, what they are called, and how to evaluate itself
    for a given parameter vector ``theta`` and input ``x``. This keeps the
    model separate from any particular fit, so the same instance can be reused
    across fits, samplers and worker processes.

    Models are either *leaves* (e.g. ``Constant``, ``PolynomialBasis``,
    ``FourierSeries`` or a user-defined model), which own a contiguous block of
    parameters, or *composites* (``CompoundModel``), which own no parameters and
    combine the outputs of their ``children``. Composites are created with the
    operators ``+ - * / **`` (and their reflected forms) and unary ``-``, or
    explicitly, e.g. ``CompoundModel(np.exp, model)``. Scalars in expressions are
    wrapped in ``FixedConstant``.

    The global parameter vector of a composite is the concatenation of its
    leaves' blocks, depth-first and left to right. Its names, indices and
    masks are given by ``model.layout`` (see ``TreeLayout``).

    Parameters
    ----------
    name : str | None, optional
        Label of the model. It is used as the key in the layout (``"poly"``,
        or ``"poly[k]"`` when the name is repeated) and as the prefix of
        parameter names when they are ambiguous. Defaults to the lower-cased
        class name. For leaf models it must not be empty and must not contain
        ``"."``, ``"["`` or ``"]"``.
    formula : str | None, optional
        Readable expression of the model, e.g. ``"(vgamma + FS)"``. Set by
        ``CompoundModel``; defaults to ``name``.

    Attributes
    ----------
    name : str
        Model label (see ``name`` above).
    formula : str
        Readable expression of the model.
    children : tuple[BaseModel, ...]
        Sub-models. Empty for leaf models.
    layout : TreeLayout
        Parameter layout of the model tree: names, ``name_to_index``,
        ``mask(key)``, ``get_index(name)`` and ``n_params``. It is rebuilt on
        each access, so it always reflects the current model.

    Notes
    -----
    Subclassing rules:

    - Leaf models must implement the ``n_params`` property and
      ``evaluate(self, theta, x, **kwargs)``, and should override
      ``param_names`` (defaults to ``p0, p1, ...``). ``evaluate`` must accept
      ``**kwargs``, even if it ignores them.
    - A subclass missing ``n_params`` or ``evaluate`` is abstract and cannot
      be instantiated, which allows intermediate base classes.
    - When subclassing a concrete model, ``evaluate`` and ``n_params`` must be
      overridden together, and overriding ``n_params`` also requires
      ``param_names``. Otherwise a ``TypeError`` is raised when the class is
      defined.
    - When the layout is built (and therefore by ``compile_model``),
      ``validate_interface`` checks every leaf: ``n_params`` must be an
      integer ``>= 0``, and ``param_names`` must hold exactly ``n_params``
      unique, non-empty names without ``"."``.
    - A model with ``children`` owns no parameters itself: its ``n_params``
      is the sum of its children's. It must implement
      ``combine(*outputs)``. Subclass ``CompoundModel`` to write a custom composite.
    - Subclasses must call ``super().__init__(name=...)``. If they don't,
      ``name`` and ``formula`` fall back to the class defaults.

    Examples
    --------
    >>> import numpy as np
    >>> from velocefw.model import BaseModel, Constant, FourierSeries
    >>> class Line(BaseModel):
    ...     @property
    ...     def n_params(self):
    ...         return 2
    ...
    ...     @property
    ...     def param_names(self):
    ...         return ["slope", "intercept"]
    ...
    ...     def evaluate(self, theta, x, **kwargs):
    ...         return theta[0] * np.asarray(x, float) + theta[1]
    >>> model = Constant(name="vgamma") + Line(name="trend") + FourierSeries(nharm=1)
    >>> model.layout.names
    ['c', 'slope', 'intercept', 'a1', 'b1']
    >>> model.layout.mask("trend")
    array([False,  True,  True, False, False])

    """

    _name: str | None = None
    _formula: str | None = None

    def __init__(self, name: str | None = None, formula: str | None = None) -> None:
        """Set name and formula of the model."""
        self._name = name  # instance attribute, overrides the class default
        self._formula = formula

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Check the subclass interface at class-definition time."""
        super().__init_subclass__(**kwargs)

        if not _is_abstract(cls, "evaluate"):
            _check_evaluate_signature(cls)

        if not _is_concrete(cls):
            return

        # Check if both evaluate, n_params and param_names have been changed
        # together and one was not forgot.
        _check_override_pair(cls, "evaluate", "n_params")
        _check_override_pair(cls, "n_params", "evaluate")
        _check_override_pair(cls, "n_params", "param_names")

    # To be implemented by subclasses.
    @property
    @abstractmethod
    def n_params(self) -> int:
        """Number of parameters in the model."""

    @property
    def param_names(self) -> list[str]:
        """Parameter names for the model.

        Should be overridden by subclasses to provide meaningful parameter
        names. By default, it returns generic names like p0, p1, ...,
        p{n_params-1}.
        """
        return [f"p{i}" for i in range(self.n_params)]

    @abstractmethod
    def evaluate(
        self,
        theta: list | np.ndarray,
        x: float | list | np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        """Evaluate the model at the given parameters `theta` and input `x`.

        Parameters
        ----------
        theta : list | np.ndarray
            The model parameters.
        x : float | list | np.ndarray
            The input values at which to evaluate the model.
        **kwargs : object
            Per-observation inputs of this model (e.g. ``group_ids``), aligned
            with ``x``. A composite takes them per model, keyed by leaf key
            (``composite.evaluate(theta, x, offsets={"group_ids": ids})``), and
            each leaf receives only its own. Configuration (e.g. a known
            period) belongs in the constructor, not here.

        Returns
        -------
        np.ndarray
            Array of model predictions for the corresponding inputs.

        """

    # Implemented methods.
    def __repr__(self) -> str:
        """Short description: class, name and number of parameters."""
        return f"<{type(self).__name__} {self.name!r}, n_params={self.n_params}>"

    @property
    def name(self) -> str:
        """Label of the model.

        The ``name`` given at construction, or the lower-cased class name.
        """
        if self._name:
            return self._name
        return self.__class__.__name__.lower()

    @property
    def formula(self) -> str:
        """Readable expression of the model.

        For example: ``"(vgamma + FS)"``; the name for leaves.
        """
        if self._formula:
            return self._formula
        return self.name

    @property
    def children(self) -> tuple[BaseModel, ...]:
        """Sub-models; empty for a leaf."""
        return ()

    @property
    def layout(self) -> TreeLayout:
        """Parameter layout of the model tree, rebuilt on each access.

        See ``TreeLayout``.
        """
        return TreeLayout.from_model(self)

    def __add__(self, other: float | np.number | BaseModel) -> CompoundModel:
        """Addition between BaseModel."""
        return CompoundModel(np.add, self, other, symbol="+")

    def __radd__(self, other: float | np.number | BaseModel) -> CompoundModel:
        """Right addition operator for model composition."""
        return CompoundModel(np.add, other, self, symbol="+")

    def __sub__(self, other: float | np.number | BaseModel) -> CompoundModel:
        """Subtraction operator for model composition."""
        return CompoundModel(np.subtract, self, other, symbol="-")

    def __rsub__(self, other: float | np.number | BaseModel) -> CompoundModel:
        """Right subtraction operator for model composition."""
        return CompoundModel(np.subtract, other, self, symbol="-")

    def __mul__(self, other: float | np.number | BaseModel) -> CompoundModel:
        """Multiplication operator for model composition."""
        return CompoundModel(np.multiply, self, other, symbol="*")

    def __rmul__(self, other: float | np.number | BaseModel) -> CompoundModel:
        """Right multiplication operator for model composition."""
        return CompoundModel(np.multiply, other, self, symbol="*")

    def __truediv__(self, other: float | np.number | BaseModel) -> CompoundModel:
        """Division operator for model composition."""
        return CompoundModel(np.divide, self, other, symbol="/")

    def __rtruediv__(self, other: float | np.number | BaseModel) -> CompoundModel:
        """Right division operator for model composition."""
        return CompoundModel(np.divide, other, self, symbol="/")

    def __pow__(self, other: float | np.number | BaseModel) -> CompoundModel:
        """Power operator for model composition."""
        return CompoundModel(np.power, self, other, symbol="**")

    def __rpow__(self, other: float | np.number | BaseModel) -> CompoundModel:
        """Right power operator for model composition."""
        return CompoundModel(np.power, other, self, symbol="**")

    def __neg__(self) -> CompoundModel:
        """Negation operator for model composition."""
        return CompoundModel(np.negative, self, symbol="-")

    def validate_interface(self) -> None:
        """Check that ``n_params`` and ``param_names`` are consistent.

        Called automatically for every leaf when the layout is built (and
        therefore by ``compile_model``), since ``n_params`` usually depends on
        constructor arguments and can only be checked on an instance.

        Raises
        ------
        TypeError
            When ``n_params`` is not an integer.
        ValueError
            When ``n_params`` is negative; when ``param_names`` does not hold
            exactly ``n_params`` entries; when a parameter name is empty,
            not a string, contains reserved characters (``".[]"``) or is
            duplicated; or when the model name is empty or contains ``"."``,
            ``"["`` or ``"]"``.

        """
        cls_name = type(self).__name__
        n_params = self.n_params
        # n_params must be a integer number
        if isinstance(n_params, bool) or not isinstance(n_params, numbers.Integral):
            msg = f"{cls_name}.n_params must be an int,"
            msg += f" got {type(n_params).__name__}."
            logger.error(msg)
            raise TypeError(msg)
        # n_params must be positive
        if n_params < 0:
            msg = f"{cls_name}.n_params must be >= 0, got {n_params}."
            logger.error(msg)
            raise ValueError(msg)

        # number of param_names must be consistent with n_params
        names = list(self.param_names)
        if len(names) != n_params:
            msg = f"{cls_name} declares n_params={n_params} but param_names has"
            msg += f" {len(names)} entries: {names}."
            logger.error(msg)
            raise ValueError(msg)

        # param_names must be (non-empty) strings and cannot contain reserved symbol.
        invalid = [
            n
            for n in names
            if not isinstance(n, str)
            or not n
            or bool(_RESERVED_MODEL_CHARS.intersection({*n}))
        ]
        if invalid:
            msg = f"{cls_name}.param_names must be non-empty strings without "
            msg += f"any reserved char `{''.join(_RESERVED_MODEL_CHARS)}`."
            msg += f" Got {invalid}."
            logger.error(msg)
            raise ValueError(msg)

        # param_names must not be duplicated
        duplicated = sorted({n for n in names if names.count(n) > 1})
        if duplicated:
            msg = f"{cls_name}.param_names contains duplicates: {duplicated}."
            logger.error(msg)
            raise ValueError(msg)

        # check model name does not contain reserved characters
        if not self.name or _RESERVED_MODEL_CHARS & set(self.name):
            msg = f"{cls_name}: model name {self.name!r} cannot contain `.`, `[` or `]`"
            logger.error(msg)
            raise ValueError(msg)

    def evaluate_local(
        self,
        theta_local: list | np.ndarray,
        x: float | list | np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        """Evaluate model at the given input ``x`` and local params ``theta_local``.

        Used by ``CompoundModel.evaluate`` on each child, so that a wrong parameter
        count fails with a clear message. The compiled path calls ``evaluate``
        directly to skip this check.

        Parameters
        ----------
        theta_local : list | np.ndarray
            The model parameters for the local sub-model.
        x : float | list | np.ndarray
            The input values at which to evaluate the model.
        **kwargs : object
            Additional keyword arguments that may be needed for evaluation
            (e.g., time of observation, etc.).


        Returns
        -------
        np.ndarray
            Array of model predictions for the corresponding inputs.

        Raises
        ------
        ValueError
            When the length of `theta_local` does not match the expected number
            of parameters for the model.

        """
        theta_local = np.asarray(theta_local, float).ravel()
        if theta_local.size != self.n_params:
            msg = f"{self.name} expected {self.n_params} params, got {theta_local.size}"
            logger.error(msg)
            raise ValueError(msg)
        return self.evaluate(theta_local, x, **kwargs)


# FixedConstant BaseModel -------------------------------------------------------------
class FixedConstant(BaseModel):
    """Fixed constant model.

    Used when a scalar value is used in a model expression. It has no parameters
    and always evaluates to the fixed value. This allows for seamless
    integration of scalar constants into model expressions without needing to
    treat them as special cases. The value is stored as a float, and the model
    can be evaluated at any input `x` to return an array of the same shape
    filled with the constant value.
    """

    def __init__(self, value: float | np.number, name: str | None = None) -> None:
        """Initialize the FixedConstant model with a fixed value.

        Parameters
        ----------
        value : float | np.number
            The constant value that this model will always return when evaluated.
        name : str | None, optional
            The name of the model. If None, the name is set to "fixed_c".

        """
        # pyrefly: ignore [unnecessary-type-conversion]
        self._value = float(value)
        if name is None:
            name = "fixed_c"
        super().__init__(name=name)

    @property
    def value(self) -> float:
        """Get the fixed constant value of the model."""
        return self._value

    @property
    def n_params(self) -> int:
        """Number of parameters in the model (always 0 for FixedConstant)."""
        return 0

    def evaluate(
        self,
        theta: list | np.ndarray,
        x: float | list | np.ndarray,
        **kwargs: object,  # noqa: ARG002
    ) -> np.ndarray:
        """Evaluate constant function.

        Parameters
        ----------
        theta : list | np.ndarray
            The model parameters (not used for FixedConstant, but included for
            compatibility with the evaluate method signature).
        x : float | list | np.ndarray
            Array of input values at which to evaluate the model. The output
            will have the same shape as `x`, but the values will be constant
            regardless of `x`.
        **kwargs : object
            Additional keyword arguments that may be needed for evaluation (not
            used for FixedConstant, but included for compatibility with the
            evaluate method signature).

        Returns
        -------
        np.ndarray
            Return a constant array of the same shape as `x` filled with the
            fixed value of the model.

        """
        del theta
        return np.full_like(x, self._value, dtype=float)


# CompoundModel to combine multiple models together ------------------------------------
class CompoundModel(BaseModel):
    """Composite model that combines the outputs of sub-models.

    A ``CompoundModel`` owns no parameters of its own. It evaluates each child on its
    own block of ``theta`` and combines the outputs with ``func(*outputs)``.
    Its parameter vector is the concatenation of its children's vectors, in
    order (depth-first, left to right for nested nodes).

    ``CompoundModel`` instances are usually created by the algebraic operators of
    ``BaseModel`` (``a + b`` gives ``CompoundModel(np.add, a, b, symbol="+")``, and
    ``-a`` gives ``CompoundModel(np.negative, a, symbol="-")``). They can also be
    built directly to apply any element-wise function, e.g.
    ``CompoundModel(np.exp, model)`` or ``CompoundModel(np.maximum, a, b)``.

    Parameters
    ----------
    func : Callable[..., np.ndarray]
        Function called as ``func(*child_outputs)``, with one array per
        operand, in order. It must accept as many arguments as there are
        operands. Use a picklable function (any NumPy ufunc, or a module-level
        function) so that a ``CompiledModel`` built from this node can be
        pickled; lambdas and local functions cannot.
    *operands : BaseModel | float | np.number
        Sub-models to combine, at least one. Scalars are wrapped in
        ``FixedConstant``.
    symbol : str | None, optional
        Symbol used to build ``formula``. With two operands it is written
        between them, ``"(a + b)"``; otherwise as a prefix, ``"-(a)"``.
        Defaults to the name of ``func``, giving e.g. ``"exp(a)"`` or
        ``"maximum(a, b)"``.
    name : str | None, optional
        Label of the node. It is not used as a layout key, since only leaf
        models get keys. Defaults to the lower-cased class name.

    Attributes
    ----------
    node_func : Callable[..., np.ndarray]
        The combining function, ``func``.
    operands : tuple[BaseModel, ...]
        The wrapped operands; same as ``children``.
    symbol : str
        Symbol used in ``formula``.

    Raises
    ------
    ValueError
        When no operand is given.
    TypeError
        When an operand is neither a ``BaseModel`` nor a real scalar.

    Notes
    -----
    - To write a custom composite, subclass ``CompoundModel`` and override
      ``combine``. The layout and the compiler call ``combine`` on every node
      that has children.
    - A composite must not own parameters: ``n_params`` is always the sum of
      the children's ``n_params``.
    - ``param_names`` returns the global names from ``layout.names``, which
      are prefixed with ``"<key>."`` where they would otherwise be ambiguous.

    Examples
    --------
    >>> import numpy as np
    >>> from velocefw.model import Constant, FourierSeries, CompoundModel
    >>> from velocefw.model import PolynomialBasis
    >>> model = Constant(name="vgamma") + FourierSeries(nharm=1)
    >>> model.formula
    '(vgamma + FS)'
    >>> model.n_params
    3
    >>> envelope = CompoundModel(np.exp, PolynomialBasis(degree=2, name="env"))
    >>> envelope.formula
    'exp(env)'
    >>> floor = Constant(name="floor")
    >>> clipped = CompoundModel(np.maximum, floor, FourierSeries(nharm=1))
    >>> clipped.layout.names
    ['c', 'a1', 'b1']

    """

    def __init__(
        self,
        func: Callable[..., np.ndarray],
        *operands: float | np.number | BaseModel,
        symbol: str | None = None,
        name: str | None = None,
    ) -> None:
        """Wrap the operands and build the formula of the node."""
        if not operands:
            msg = "CompoundModel needs at least one operand."
            logger.error(msg)
            raise ValueError(msg)

        self.node_func = func
        self.operands = tuple(_wrap_scalar(op) for op in operands)
        self.symbol = symbol or getattr(func, "__name__", type(func).__name__)
        formulas = [c.formula for c in self.operands]
        if symbol and len(formulas) == 2:  # noqa: PLR2004
            formula = f"({formulas[0]} {symbol} {formulas[1]})"  # (a + b)
        else:
            formula = (
                f"{self.symbol}({', '.join(formulas)})"  # -(a), exp(a), maximum(a, b)
            )

        super().__init__(name=name, formula=formula)

    @property
    def children(self) -> tuple[BaseModel, ...]:
        """Sub-models combined by this node, in parameter order."""
        return self.operands

    @property
    def n_params(self) -> int:
        """Total number of parameters: the sum over ``children``."""
        return sum(c.n_params for c in self.operands)

    @property
    def param_names(self) -> list[str]:
        """Global parameter names of the sub-tree, as in ``layout.names``."""
        return self.layout.names

    def combine(self, *outputs: np.ndarray) -> np.ndarray:
        """Combine the children's outputs into the output of this node.

        Parameters
        ----------
        *outputs : np.ndarray
            One output per child, in the order of ``children``.

        Returns
        -------
        np.ndarray
            ``func(*outputs)``. Override this method in a subclass to define
            a custom combination.

        """
        return self.node_func(*outputs)

    def evaluate(
        self,
        theta: list | np.ndarray,
        x: float | list | np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        """Evaluate every leaf on its block of ``theta`` and combine them.

        Same signature as ``BaseModel.evaluate``. For a composite, the keyword
        names are the leaf keys of ``self.layout`` and each value holds that
        leaf's keyword arguments, so a composite is called as
        ``model.evaluate(theta, x, offsets={"group_ids": ids})``, or, with a
        mapping (needed for keys such as ``"poly[1]"``),
        ``model.evaluate(theta, x, **model_kwargs)``. Each leaf receives only
        its own entry. The tree is evaluated with the same function
        ``compile_model`` builds, so both route the inputs the same way.

        Parameters
        ----------
        theta : list | np.ndarray
            Parameters of the whole sub-tree, of length ``n_params``.
        x : float | list | np.ndarray
            Input values at which to evaluate the model.
        **kwargs : object
            Leaf key -> mapping of that leaf's keyword arguments.

        Returns
        -------
        np.ndarray
            Output of the tree, with the shape of ``x``.

        Raises
        ------
        ValueError
            When ``theta`` does not have exactly ``n_params`` values.
        KeyError, TypeError
            When a keyword is not a leaf key or its value is not a mapping
            (see ``TreeLayout.check_model_kwargs``).

        """
        theta = np.asarray(theta, float).ravel()
        if theta.size != self.n_params:
            msg = f"{self.formula} expected {self.n_params} params, got {theta.size}."
            logger.error(msg)
            raise ValueError(msg)
        layout = self.layout
        model_kwargs = layout.check_model_kwargs(kwargs)
        fn = build_tree_fn(self, layout)
        return np.asarray(fn(theta, np.asarray(x, float), model_kwargs))

    def __repr__(self) -> str:
        """Short description: the formula and the total number of parameters."""
        return f"<CompoundModel {self.formula}, n_params={self.n_params}>"
