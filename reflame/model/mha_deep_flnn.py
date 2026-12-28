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
    def input_size(self):
        return self.hidden[0].input_size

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

    variables: tuple
    choices: tuple
    inputs: int
    outputs: int
    degree: int
    act_name: str
    classifier: bool

    def __call__(self, solution):
        values = {}
        for var in self.variables:
            values[var.name] = var.decode(solution[: var.n_vars])
            solution = solution[var.n_vars :]
        degree = int(values["n_funcs"][0]) if "n_funcs" in values else self.degree
        if "hidden_layers" in values:
            depth = int(values["hidden_layers"][0])
            widths = values["neurons"][:depth].tolist()
        else:
            index = values["architecture"][0] if "architecture" in values else 0
            widths = self.choices[index]
        layout = _layout(self.inputs * degree, widths, degree, self.outputs)
        hidden = []
        offset = 0
        for width, size in layout[:-1]:
            hidden.append(_Readout.from_solution(solution[offset : offset + size], width, "tanh", False))
            offset += size
        outputs, size = layout[-1]
        readout = _Readout.from_solution(solution[offset : offset + size], outputs, self.act_name, self.classifier)
        return _DeepNetwork(tuple(hidden), readout, degree)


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


def _interval(name, values, maximum=None):
    if (
        not isinstance(values, (tuple, list))
        or len(values) != 2
        or any(isinstance(v, bool) or not isinstance(v, Integral) for v in values)
        or not 1 <= values[0] <= values[1]
        or (maximum is not None and values[1] > maximum)
    ):
        limit = f" up to {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be an inclusive (min, max) pair of positive integers{limit}")
    return tuple(map(int, values))


def _width_ranges(neurons, depth, hidden_sizes):
    if neurons is None:
        if not isinstance(hidden_sizes, (tuple, list)) or len(hidden_sizes) not in (1, depth):
            raise ValueError("Provide one fixed width or one per possible layer in hidden_sizes")
        neurons = [(width, width) for width in hidden_sizes]
        if len(neurons) == 1:
            neurons *= depth
    if not isinstance(neurons, (tuple, list)) or not neurons:
        raise ValueError("neurons_range must be a pair or a sequence of pairs")
    if not isinstance(neurons[0], (tuple, list)):
        return (_interval("neurons_range", neurons),) * depth
    if len(neurons) != depth:
        raise ValueError("Provide one neurons_range pair per possible hidden layer")
    return tuple(_interval("neurons_range", pair) for pair in neurons)


def _max_parameters(inputs, widths, degree, outputs, min_depth):
    # A narrow last layer can make a deeper network smaller for many outputs.
    # Check every allowed stopping point in a single pass over the upper widths.
    total = largest = 0
    for depth, width in enumerate(widths, 1):
        total += (inputs + 1) * width
        inputs = width * degree
        if depth >= min_depth:
            largest = max(largest, total + (inputs + 1) * outputs)
    return largest


class _DeepSearch:
    def _expansion_degree(self, *, fitting):
        if not fitting:
            return self.n_funcs_
        if self.n_funcs_range is None:
            return self.n_funcs
        return _interval("n_funcs_range", self.n_funcs_range, 10)[1]

    def _topology_space(self, inputs, degree):
        if self.hidden_layers_range is None and self.neurons_range is None:
            choices = self.architecture_candidates
            if choices is None:
                choices = (self.hidden_sizes,)
            if not isinstance(choices, (tuple, list)) or not choices:
                raise ValueError("architecture_candidates must be a nonempty list or tuple of architectures")
            layouts = (_layout(inputs, widths, degree, self.n_outputs_) for widths in choices)
            size = max(sum(count for _, count in layout) for layout in layouts)
            variables = []
            if len(choices) > 1:
                variables.append(IntegerVar(lb=0, ub=len(choices) - 1, name="architecture"))
            return variables, tuple(choices), size

        if self.architecture_candidates is not None:
            raise ValueError(
                "architecture_candidates cannot be combined with hidden_layers_range or neurons_range"
            )
        depths = self.hidden_layers_range
        if depths is None:
            if not isinstance(self.hidden_sizes, (list, tuple)) or not self.hidden_sizes:
                raise ValueError("hidden_sizes must supply the fixed depth when hidden_layers_range is omitted")
            depths = (len(self.hidden_sizes),) * 2
        low, high = _interval("hidden_layers_range", depths)
        ranges = _width_ranges(self.neurons_range, high, self.hidden_sizes)
        lower, upper = zip(*ranges)
        variables = [
            IntegerVar(lb=low, ub=high, name="hidden_layers"),
            IntegerVar(lb=lower, ub=upper, name="neurons"),
        ]
        size = _max_parameters(inputs, upper, degree, self.n_outputs_, low)
        return variables, (), size

    def _search_space(self, inputs, lb, ub):
        if (
            not isinstance(self.complexity_penalty, Real)
            or not np.isfinite(self.complexity_penalty)
            or self.complexity_penalty < 0
        ):
            raise ValueError("complexity_penalty must be finite and nonnegative")
        degree = self._expansion_degree(fitting=True)
        variables, choices, max_size = self._topology_space(inputs, degree)
        if self.n_funcs_range is not None:
            low, high = self.n_funcs_range
            variables.append(IntegerVar(lb=int(low), ub=int(high), name="n_funcs"))
        weights = _weight_bounds(max_size, lb, ub)
        bounds = [*variables, weights] if variables else weights
        decode = _Decoder(
            tuple(variables),
            choices,
            self.n_features_in_,
            self.n_outputs_,
            degree,
            self.act_name,
            is_classifier(self),
        )
        return bounds, decode

    @property
    def n_funcs_(self):
        """Expansion degree selected for the input and every hidden projection."""
        return self.network_.degree

    @property
    def n_hidden_layers_(self):
        """Number of active hidden projections."""
        return len(self.network_.hidden)

    @property
    def hidden_sizes_(self):
        """Widths of the hidden projections in the selected network."""
        return tuple(layer.b.size for layer in self.network_.hidden)


class MhaDeepFlnnRegressor(_DeepSearch, MhaFlnnRegressor):
    """Optimize all deep FLNN weights and biases with a Mealpy regression objective.

    Set ``hidden_layers_range``, ``neurons_range`` and ``n_funcs_range`` to inclusive
    integer pairs to search depth, individual widths and expansion degree.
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
        hidden_layers_range=None,
        neurons_range=None,
        n_funcs_range=None,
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
        self.hidden_layers_range = hidden_layers_range
        self.neurons_range = neurons_range
        self.n_funcs_range = n_funcs_range


class MhaDeepFlnnClassifier(_DeepSearch, MhaFlnnClassifier):
    """Optimize deep FLNN projections and class scores with a Mealpy objective.

    Set ``hidden_layers_range``, ``neurons_range`` and ``n_funcs_range`` to inclusive
    integer pairs to search depth, individual widths and expansion degree.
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
        hidden_layers_range=None,
        neurons_range=None,
        n_funcs_range=None,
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
        self.hidden_layers_range = hidden_layers_range
        self.neurons_range = neurons_range
        self.n_funcs_range = n_funcs_range
