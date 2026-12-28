"""Mealpy training of deep functional links with optional architecture search."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from mealpy import IntegerVar
from sklearn.base import is_classifier

from reflame.model.mha_flnn import MhaFlnnClassifier, MhaFlnnRegressor, _Readout, _weight_bounds
from reflame.utils.expand_util import expand_chebyshev


@dataclass
class _DeepNetwork:
    hidden: tuple
    readout: _Readout
    degree: int

    @property
    def n_parameters(self):
        return sum(layer.n_parameters for layer in self.hidden) + self.readout.n_parameters

    def get_weights(self):
        return [layer.get_weights() for layer in (*self.hidden, self.readout)]

    def predict(self, features):
        for layer in self.hidden:
            features = expand_chebyshev(layer.predict(features), self.degree)
        return self.readout.predict(features)


@dataclass
class _Decoder:
    """Map a fixed-length solution to the active layers without mutating shared weights."""

    layouts: tuple
    selector: object
    degree: int
    act_name: str
    classifier: bool

    def __call__(self, solution):
        index = 0
        if self.selector is not None:
            index = self.selector.decode(solution[:1])[0]
            solution = solution[1:]
        hidden = []
        offset = 0
        layout = self.layouts[index]
        for width, size in layout[:-1]:
            hidden.append(_Readout.from_solution(solution[offset : offset + size], width, "tanh", False))
            offset += size
        outputs, size = layout[-1]
        readout = _Readout.from_solution(solution[offset : offset + size], outputs, self.act_name, self.classifier)
        return _DeepNetwork(tuple(hidden), readout, self.degree)


def _layout(inputs, widths, degree, outputs):
    """Return (output width, weight and bias count) for each affine layer."""
    if not isinstance(widths, (tuple, list)) or not widths:
        raise ValueError("Each architecture must be a nonempty tuple or list of hidden widths")
    layers = []
    for width in widths:
        if isinstance(width, bool) or not isinstance(width, Integral) or width < 1:
            raise ValueError("Hidden widths must be positive integers")
        width = int(width)
        layers.append((width, (inputs + 1) * width))
        inputs = width * degree
    layers.append((outputs, (inputs + 1) * outputs))
    return tuple(layers)


class _DeepSearch:
    def _search_space(self, inputs, lb, ub):
        if (
            not isinstance(self.complexity_penalty, Real)
            or not np.isfinite(self.complexity_penalty)
            or self.complexity_penalty < 0
        ):
            raise ValueError("complexity_penalty must be finite and nonnegative")
        choices = self.architecture_candidates
        if choices is None:
            choices = (self.hidden_sizes,)
        if not isinstance(choices, (tuple, list)) or not choices:
            raise ValueError("architecture_candidates must be a nonempty list or tuple of architectures")
        layouts = tuple(_layout(inputs, widths, self.n_funcs, self.n_outputs_) for widths in choices)
        # All population members must have equal length. Smaller networks ignore unused trailing genes.
        max_size = max(sum(size for _, size in layout) for layout in layouts)
        bounds = _weight_bounds(max_size, lb, ub)
        selector = None
        if len(layouts) > 1:
            selector = IntegerVar(lb=0, ub=len(layouts) - 1, name="architecture")
            bounds = [selector, bounds]
        return bounds, _Decoder(layouts, selector, self.n_funcs, self.act_name, is_classifier(self))

    @property
    def hidden_sizes_(self):
        """Widths of the hidden projections in the selected network."""
        return tuple(layer.b.size for layer in self.network_.hidden)


class MhaDeepFlnnRegressor(_DeepSearch, MhaFlnnRegressor):
    """Optimize all deep FLNN weights and biases with a Mealpy regression objective.

    Use a fixed ``hidden_sizes`` tuple or pass ``architecture_candidates`` to select
    depth and widths jointly with the weights. The optional ``complexity_penalty``
    charges a cost per active scalar parameter. For multiple targets, ``obj_weights``
    determines the relative contribution of each target.
    """

    def __init__(
        self,
        hidden_sizes=(8,),
        expand_name="chebyshev",
        n_funcs=2,
        act_name="none",
        obj_name="MSE",
        optimizer="OriginalGWO",
        optimizer_paras=None,
        verbose=False,
        obj_weights=None,
        seed=None,
        mode="single",
        n_workers=None,
        lb=-1.0,
        ub=1.0,
        architecture_candidates=None,
        complexity_penalty=0.0,
    ):
        super().__init__(
            expand_name,
            n_funcs,
            act_name,
            obj_name,
            optimizer,
            optimizer_paras,
            verbose,
            obj_weights,
            seed,
            mode,
            n_workers,
            lb,
            ub,
        )
        self.hidden_sizes = hidden_sizes
        self.architecture_candidates = architecture_candidates
        self.complexity_penalty = complexity_penalty


class MhaDeepFlnnClassifier(_DeepSearch, MhaFlnnClassifier):
    """Optimize deep FLNN projections and class scores with a Mealpy objective.

    Use ``hidden_sizes`` for a fixed network. When supplied, ``architecture_candidates``
    replaces that tuple with a choice of networks. The optional ``complexity_penalty``
    charges a cost per active scalar parameter. Cross-entropy is minimized by default.
    """

    def __init__(
        self,
        hidden_sizes=(8,),
        expand_name="chebyshev",
        n_funcs=2,
        act_name="none",
        obj_name="CEL",
        optimizer="OriginalGWO",
        optimizer_paras=None,
        verbose=False,
        seed=None,
        mode="single",
        n_workers=None,
        lb=-1.0,
        ub=1.0,
        architecture_candidates=None,
        complexity_penalty=0.0,
    ):
        super().__init__(
            expand_name,
            n_funcs,
            act_name,
            obj_name,
            optimizer,
            optimizer_paras,
            verbose,
            seed,
            mode,
            n_workers,
            lb,
            ub,
        )
        self.hidden_sizes = hidden_sizes
        self.architecture_candidates = architecture_candidates
        self.complexity_penalty = complexity_penalty
