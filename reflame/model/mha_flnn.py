"""NumPy FLNNs with independent, picklable Mealpy objective evaluations."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from mealpy import FloatVar, Optimizer, get_all_optimizers
from sklearn.base import is_classifier

from reflame.base_flnn import (
    BaseFlnn,
    ClassificationMixin,
    RegressionMixin,
    classification_scores,
    regression_scores,
)
from reflame.utils import activation

_OPTIMIZERS = get_all_optimizers(verbose=False)


@dataclass
class _Readout:
    w: np.ndarray
    b: np.ndarray
    act_name: str
    classifier: bool

    @classmethod
    def from_solution(cls, solution, outputs, act_name, classifier):
        return cls(solution[:-outputs].reshape(-1, outputs), solution[-outputs:], act_name, classifier)

    def get_weights(self):
        return {"w": self.w.copy(), "b": self.b.copy()}

    def predict(self, features):
        values = getattr(activation, self.act_name)(features @ self.w + self.b)
        if self.classifier and self.act_name not in ("softmax", "softmin"):
            return activation.softmax(values)
        return values


@dataclass
class _Objective:
    features: np.ndarray
    targets: np.ndarray
    outputs: int
    act_name: str
    classifier: bool
    metric: str
    weights: object

    def __call__(self, solution):
        # Never change shared model weights while workers evaluate a population.
        network = _Readout.from_solution(solution, self.outputs, self.act_name, self.classifier)
        pred = network.predict(self.features)
        if self.classifier:
            return classification_scores(self.targets, pred, [self.metric], self.outputs)[self.metric]
        values = regression_scores(self.targets, pred, [self.metric], self.features.shape)[self.metric]
        return float(np.average(np.atleast_1d(values), weights=self.weights))


class BaseMhaFlnn(BaseFlnn):
    """Optimize all readout weights and biases with a fresh optimizer on every fit."""

    SUPPORTED_OPTIMIZERS = sorted(_OPTIMIZERS)
    SUPPORTED_REG_OBJECTIVES = BaseFlnn.SUPPORTED_REG_METRICS
    SUPPORTED_CLS_OBJECTIVES = BaseFlnn.SUPPORTED_CLS_METRICS

    def _optimizer(self):
        if isinstance(self.optimizer, Optimizer):
            opt = deepcopy(self.optimizer)
            if self.optimizer_paras:
                opt.set_parameters(self.optimizer_paras)
            return opt
        if self.optimizer not in _OPTIMIZERS:
            raise ValueError(f"Unknown Mealpy optimizer {self.optimizer}")
        options = self.optimizer_paras if self.optimizer_paras is not None else {"epoch": 500, "pop_size": 50}
        return _OPTIMIZERS[self.optimizer](**options)

    def fit(self, X, y, lb=None, ub=None, save_population=False):
        """Fit within scalar or per-parameter bounds using single, swarm, thread or process mode."""
        features, targets = self._prepare(X, y)
        classifier = is_classifier(self)
        metrics = self.SUPPORTED_CLS_OBJECTIVES if classifier else self.SUPPORTED_REG_OBJECTIVES
        if self.obj_name not in metrics:
            raise ValueError(f"Invalid objective {self.obj_name}. Choose from {list(metrics)}")
        if self.act_name.startswith("_") or not callable(getattr(activation, self.act_name, None)):
            raise ValueError(f"Unknown activation {self.act_name}")
        weights = getattr(self, "obj_weights", None)
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if (
                weights.shape != (self.n_outputs_,)
                or not np.isfinite(weights).all()
                or np.any(weights < 0)
                or not weights.sum()
            ):
                raise ValueError("Provide nonnegative obj_weights with positive sum, one per output")
        size = (features.shape[1] + 1) * self.n_outputs_
        lb = self.lb if lb is None else lb
        ub = self.ub if ub is None else ub
        lower, upper = [np.broadcast_to(np.asarray(bound, dtype=float), (size,)).copy() for bound in (lb, ub)]
        if not (np.isfinite(lower).all() and np.isfinite(upper).all() and np.all(lower < upper)):
            raise ValueError("Bounds must be finite with lb < ub")
        objective = _Objective(
            features, targets, self.n_outputs_, self.act_name, classifier, self.obj_name, weights
        )
        problem = dict(
            obj_func=objective,
            bounds=FloatVar(lb=lower, ub=upper),
            minmax=metrics[self.obj_name],
            log_to="console" if self.verbose else None,
            save_population=save_population,
        )
        opt = self._optimizer()
        if self.mode in ("thread", "process") and not opt.is_parallelizable:
            raise ValueError(f"{opt.get_name()} does not support parallel evaluation")
        best = opt.solve(problem, mode=self.mode, n_workers=self.n_workers, seed=self.seed)
        self.network_ = _Readout.from_solution(best.solution.copy(), self.n_outputs_, self.act_name, classifier)
        self.loss_train_ = np.asarray(opt.history.list_global_best_fit)
        # Release the training matrix before storing or serializing the fitted optimizer.
        opt.problem.obj_func = None
        self.optimizer_ = opt
        return self

    def _output(self, features):
        return self.network_.predict(features)


class MhaFlnnRegressor(RegressionMixin, BaseMhaFlnn):
    """Minimize or maximize a PerMetrics objective, averaging outputs with optional obj_weights."""

    def __init__(
        self,
        expand_name="chebyshev",
        n_funcs=4,
        act_name="none",
        obj_name="MSE",
        optimizer="BaseGA",
        optimizer_paras=None,
        verbose=False,
        obj_weights=None,
        seed=None,
        mode="single",
        n_workers=None,
        lb=-1.0,
        ub=1.0,
    ):
        self.expand_name = expand_name
        self.n_funcs = n_funcs
        self.act_name = act_name
        self.obj_name = obj_name
        self.optimizer = optimizer
        self.optimizer_paras = optimizer_paras
        self.verbose = verbose
        self.obj_weights = obj_weights
        self.seed = seed
        self.mode = mode
        self.n_workers = n_workers
        self.lb = lb
        self.ub = ub


class MhaFlnnClassifier(ClassificationMixin, BaseMhaFlnn):
    """Optimize a label or probability metric on the training partition."""

    def __init__(
        self,
        expand_name="chebyshev",
        n_funcs=4,
        act_name="none",
        obj_name="AS",
        optimizer="BaseGA",
        optimizer_paras=None,
        verbose=False,
        seed=None,
        mode="single",
        n_workers=None,
        lb=-1.0,
        ub=1.0,
    ):
        self.expand_name = expand_name
        self.n_funcs = n_funcs
        self.act_name = act_name
        self.obj_name = obj_name
        self.optimizer = optimizer
        self.optimizer_paras = optimizer_paras
        self.verbose = verbose
        self.seed = seed
        self.mode = mode
        self.n_workers = n_workers
        self.lb = lb
        self.ub = ub
