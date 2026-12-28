"""Common estimator, metric and persistence API for functional link networks."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from permetrics import ClassificationMetric, RegressionMetric
from sklearn.base import BaseEstimator, ClassifierMixin, MultiOutputMixin, RegressorMixin, is_classifier
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, column_or_1d

from reflame.utils.evaluator import get_all_classification_metrics, get_all_regression_metrics
from reflame.utils.expand_util import expand
from reflame.utils.validation import validate_data

PROBABILITY_METRICS = {"CEL", "BSL", "HGL", "KLDL", "ROC-AUC", "ROC", "AUC", "GINI", "APS", "TKAS", "ECE", "MCE"}


def classification_scores(y, pred, methods, n_classes):
    """Route each metric to the appropriate representation of encoded predictions."""
    probabilities = pred.ndim == 2 and pred.shape[1] > 1
    labels = pred.argmax(axis=1) if probabilities else pred.ravel()
    result = {}
    for key in methods:
        if key not in ClassificationMetric.SUPPORT:
            raise ValueError(f"Unknown classification metric {key}")
        if key in PROBABILITY_METRICS:
            if not probabilities:
                raise ValueError(f"{key} requires predict_proba output")
            result[key] = getattr(ClassificationMetric(y, pred), key)()
        else:
            average = "binary" if n_classes == 2 else "weighted"
            result[key] = getattr(ClassificationMetric(y, labels), key)(average=average)
    return result


def regression_scores(y, pred, methods, shape):
    """Supply design dimensions to metrics that estimate residual degrees of freedom."""
    if not set(methods).issubset(RegressionMetric.SUPPORT):
        raise ValueError(f"Unknown regression metric in {methods}")
    params = []
    for key in methods:
        if key in ("AR2", "ACOD", "RSE"):
            if shape[0] <= shape[1] + 1:
                raise ValueError(f"{key} requires more samples than expanded features plus one")
            params.append({"X_shape": shape})
        else:
            params.append(None)
    return RegressionMetric(y, pred).get_metrics_by_list_names(methods, params)


class BaseFlnn(BaseEstimator):
    """Expand features once per fit and validate feature count and names on prediction."""

    SUPPORTED_CLS_METRICS = get_all_classification_metrics()
    SUPPORTED_REG_METRICS = get_all_regression_metrics()

    def _expansion_degree(self, *, fitting):
        return self.n_funcs

    def _prepare(self, X, y):
        classifier = is_classifier(self)
        X, y = validate_data(self, X, y, dtype=np.float64, multi_output=True, y_numeric=not classifier)
        if classifier:
            y = column_or_1d(y, warn=True)
            check_classification_targets(y)
            self.encoder_ = LabelEncoder().fit(y)
            self.classes_ = self.encoder_.classes_
            if len(self.classes_) < 2:
                raise ValueError("Found only one class. Classification requires at least two classes")
            y = self.encoder_.transform(y)
            self.n_outputs_ = len(self.classes_)
        else:
            self.single_output_ = y.ndim == 1
            y = np.asarray(y, dtype=float).reshape(len(X), -1)
            self.n_outputs_ = y.shape[1]
        return expand(X, self.expand_name, self._expansion_degree(fitting=True)), y

    def transform_X(self, X):
        """Return the deterministic feature matrix used by the fitted estimator."""
        check_is_fitted(self, "network_")
        X = validate_data(self, X, reset=False, dtype=float)
        return expand(X, self.expand_name, self._expansion_degree(fitting=False))

    @property
    def network(self):
        return self.network_

    @property
    def loss_train(self):
        return self.loss_train_

    def score(self, X, y, method=None, sample_weight=None):
        """Return accuracy or R² by default, or a named PerMetrics value."""
        if method is not None:
            if sample_weight is not None:
                raise ValueError("sample_weight is only available for the default score")
            return self.scores(X, y, [method])[method]
        metric = accuracy_score if is_classifier(self) else r2_score
        return metric(y, self.predict(X), sample_weight=sample_weight)

    def scores(self, X, y, list_methods=None):
        """Calculate multiple metrics, automatically selecting probabilities when needed."""
        pred = self.predict_proba(X) if is_classifier(self) else self.predict(X)
        return self.evaluate(y, pred, list_methods)

    def evaluate(self, y_true, y_pred, list_metrics=None):
        """Evaluate previously computed predictions in the original label space."""
        if is_classifier(self):
            y = self.encoder_.transform(column_or_1d(y_true))
            pred = np.asarray(y_pred)
            if pred.ndim == 1 or (pred.ndim == 2 and pred.shape[1] == 1):
                pred = self.encoder_.transform(pred.ravel())
            elif pred.shape != (len(y), len(self.classes_)):
                raise ValueError("Expected one probability column per class")
            return classification_scores(y, pred, list_metrics or ("AS", "RS"), len(self.classes_))
        methods = list_metrics or ("MSE", "MAE")
        shape = (len(y_true), self.n_features_in_ * self._expansion_degree(fitting=False))
        return regression_scores(y_true, y_pred, methods, shape)

    def save_loss_train(self, save_path="history", filename="loss.csv"):
        Path(save_path).mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"epoch": np.arange(1, len(self.loss_train_) + 1), "loss": self.loss_train_}).to_csv(
            Path(save_path) / filename, index=False
        )

    def save_metrics(self, y_true, y_pred, list_metrics=None, save_path="history", filename="metrics.csv"):
        Path(save_path).mkdir(parents=True, exist_ok=True)
        results = self.evaluate(y_true, y_pred, list_metrics)
        pd.DataFrame({key: np.atleast_1d(value) for key, value in results.items()}).to_csv(
            Path(save_path) / filename, index=False
        )

    def save_y_predicted(self, X, y_true, save_path="history", filename="y_predicted.csv"):
        Path(save_path).mkdir(parents=True, exist_ok=True)
        pred = self.predict(X)
        columns = {}
        for name, values in (("y_true", y_true), ("y_pred", pred)):
            matrix = np.asarray(values).reshape(len(pred), -1)
            for i, col in enumerate(matrix.T):
                columns[name if matrix.shape[1] == 1 else f"{name}_{i}"] = col
        pd.DataFrame(columns).to_csv(Path(save_path) / filename, index=False)

    def save_model(self, save_path="history", filename="model.pkl"):
        Path(save_path).mkdir(parents=True, exist_ok=True)
        with (Path(save_path) / (filename if filename.endswith(".pkl") else filename + ".pkl")).open(
            "wb"
        ) as stream:
            pickle.dump(self, stream)

    @staticmethod
    def load_model(load_path="history", filename="model.pkl"):
        """Only load files from a trusted source."""
        with (Path(load_path) / (filename if filename.endswith(".pkl") else filename + ".pkl")).open(
            "rb"
        ) as stream:
            return pickle.load(stream)


class ClassificationMixin(ClassifierMixin):
    """Class probabilities follow the column order in ``classes_``."""

    score = BaseFlnn.score

    def predict_proba(self, X):
        return self._output(self.transform_X(X))

    def predict(self, X, return_prob=False):
        probabilities = self.predict_proba(X)
        return probabilities if return_prob else self.classes_[probabilities.argmax(axis=1)]


class RegressionMixin(MultiOutputMixin, RegressorMixin):
    """Preserve the dimensionality of the training targets."""

    score = BaseFlnn.score

    def predict(self, X, return_prob=False):
        pred = self._output(self.transform_X(X))
        return pred.ravel() if self.single_output_ else pred
