"""Model framework: stateless models, composition, parameter layout and compilation.

Models only *evaluate* mathematical expressions for given parameters and
inputs. They never store parameter values, which are passed to
``evaluate(theta, x, **kwargs)``. This keeps a model separate from any
particular fit, so one instance can be reused across fits, samplers and
worker processes.

Models
------
- ``BaseModel``: abstract base class. A leaf model implements the
  ``n_params`` property and ``evaluate(self, theta, x, **kwargs)``, and
  should override ``param_names``. A subclass missing either method is
  abstract and cannot be instantiated. When subclassing a concrete model,
  ``evaluate`` and ``n_params`` must be overridden together (and
  ``param_names`` with ``n_params``). ``validate_interface`` checks every
  leaf when the layout is built.
- ``CompoundModel``: composite model that owns no parameters and combines the
  outputs of its ``children`` with ``func(*outputs)``. It is created by the
  operators ``+ - * / **`` (and their reflected forms) and unary ``-``, or
  directly, e.g. ``CompoundModel(np.exp, model)``.
- ``FixedConstant``: parameter-free leaf; scalars in expressions are wrapped
  in it automatically.
- Built-in leaves: ``Constant``, ``PolynomialBasis``, ``FourierSeries``.
- Abstract methods for ``LinearModel`` and ``PeriodicModel`` (with ``calculate_phase``).

Layout
------
``model.layout`` returns a ``TreeLayout``, with one ``Leaf`` (a contiguous
block of theta) per leaf model, in depth-first, left-to-right order.

- ``n_params``: total number of parameters.
- ``names``: global parameter names. Each leaf gets a key, its model name,
  or ``name[k]`` when the name is repeated. All parameters of a leaf are
  prefixed ``"<key>."`` when its key is repeated or when any of its names
  also appears in another leaf; otherwise the bare names are kept.
- ``name_to_index`` and ``get_index(name)``: position of a name in theta;
  ``get_index`` also accepts the always-valid ``"<key>.<local>"`` form.
- ``model_names()`` and ``mask(key)``: keys in theta order, and a boolean
  mask selecting one leaf's parameters.

Model names must not contain ``"."``, ``"["`` or ``"]"``, and parameter
names must not contain ``"."``, so global names are unique by construction.

Parametrization
---------------
A ``Parametrization`` maps the free parameters to the full theta vector.
It is built by ``compile_model`` from two optional arguments:

- ``fixed={index: value}``: parameters held at a constant value.
- ``shared=[[i, j, ...], ...]``: each group of indices shares one free
  parameter (tied parameters).

Indices refer to the full vector; use ``model.layout.get_index(name)``.

Compilation
-----------
``compile_model(model, fixed=None, shared=())`` walks the tree once and
returns a ``CompiledModel``, called as ``compiled(theta_free, x=x)``, which
matters inside optimisers and MCMC. It exposes ``n_params``,
``n_params_free``, ``param_names`` and ``param_names_free``, and it can be
pickled; its function is rebuilt on load.

Notes
-----
``theta`` always denotes a parameter vector: the full vector for
``evaluate`` and ``layout``, and the free vector for ``CompiledModel``.

"""

from velocefw.model.abstract_models import LinearModel, PeriodicModel, calculate_phase
from velocefw.model.base import BaseModel, CompoundModel, FixedConstant
from velocefw.model.compile import CompiledModel, compile_model
from velocefw.model.implemented_models import (
    Constant,
    FourierSeries,
    GroupOffsets,
    PolynomialBasis,
)
from velocefw.model.layout import Leaf, TreeLayout
from velocefw.model.parametrization import Parametrization

__all__ = [
    "BaseModel",
    "CompiledModel",
    "CompoundModel",
    "Constant",
    "FixedConstant",
    "FourierSeries",
    "GroupOffsets",
    "Leaf",
    "LinearModel",
    "Parametrization",
    "PeriodicModel",
    "PolynomialBasis",
    "TreeLayout",
    "calculate_phase",
    "compile_model",
]
