"""Deterministic least-squares training for shallow functional link networks."""

import numpy as np
from scipy.special import softmax
from sklearn.base import is_classifier
from sklearn.linear_model import Ridge

from reflame.base_flnn import BaseFlnn, ClassificationMixin, RegressionMixin


class _RidgeFlnn(BaseFlnn):
    def __init__(self, expand_name="chebyshev", n_funcs=4, alpha=1.0, fit_intercept=True):
        self.expand_name = expand_name
        self.n_funcs = n_funcs
        self.alpha = alpha
        self.fit_intercept = fit_intercept

    def fit(self, X, y):
        """Solve an L2-regularized least-squares problem using SVD, with no random initialization."""
        features, target = self._prepare(X, y)
        if is_classifier(self):
            target = np.eye(self.n_outputs_)[target]
        network = Ridge(alpha=self.alpha, fit_intercept=self.fit_intercept, solver="svd")
        network.fit(features, target)
        self.network_ = network
        self.coef_ = network.coef_
        self.intercept_ = network.intercept_
        residual = network.predict(features).reshape(target.shape) - target
        self.loss_train_ = [float(np.mean(residual**2))]
        return self

    def _output(self, features):
        values = self.network_.predict(features).reshape(len(features), self.n_outputs_)
        return softmax(values, axis=1) if is_classifier(self) else values


class RidgeFlnnRegressor(RegressionMixin, _RidgeFlnn):
    """Fit expanded features to continuous targets. Alpha controls the L2 penalty."""


class RidgeFlnnClassifier(ClassificationMixin, _RidgeFlnn):
    """Fit one-hot targets by ridge regression. Softmax scores are uncalibrated."""
