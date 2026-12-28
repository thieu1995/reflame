#!/usr/bin/env python
# Created by "Thieu" at 18:17, 24/10/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer
from sklearn.utils.validation import check_is_fitted, check_array
from reflame.utils.validation import validate_data
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler


class TimeSeriesDifferencer:
    def __init__(self, interval=1):
        if not isinstance(interval, (int, np.integer)) or interval < 1:
            raise ValueError("Interval for differencing must be at least 1.")
        self.original_data = None
        self.interval = interval

    def difference(self, X):
        self.original_data = X.copy()
        return np.array([X[i] - X[i - self.interval] for i in range(self.interval, len(X))])

    def inverse_difference(self, diff_data):
        if self.original_data is None:
            raise ValueError("Original data is required for inversion.")
        return np.array(
            [
                diff_data[i - self.interval] + self.original_data[i - self.interval]
                for i in range(self.interval, len(self.original_data))
            ]
        )


class FeatureEngineering:
    def __init__(self):
        """
        Initialize the FeatureEngineering class
        """
        # Check if the threshold is a valid number
        pass

    def create_threshold_binary_features(self, X, threshold):
        """
        Perform feature engineering to add binary indicator columns for values below the threshold.
        Add each new column right after the corresponding original column.

        Args:
        X (numpy.ndarray): The input 2D matrix of shape (n_samples, n_features).
        threshold (float): The threshold value for identifying low values.

        Returns:
        numpy.ndarray: The updated 2D matrix with binary indicator columns.
        """
        # Check if X is a NumPy array
        if not isinstance(X, np.ndarray) or X.ndim != 2:
            raise ValueError("Input X should be a 2D NumPy array.")
        # Check if the threshold is a valid number
        if not (isinstance(threshold, int) or isinstance(threshold, float)):
            raise ValueError("Threshold should be a numeric value.")

        # Create a new matrix to hold the original and new columns
        X_new = np.zeros((X.shape[0], X.shape[1] * 2))
        # Iterate over each column in X
        for idx in range(X.shape[1]):
            feature_values = X[:, idx]
            # Create a binary indicator column for values below the threshold
            indicator_column = (feature_values < threshold).astype(int)
            # Add the original column and indicator column to the new matrix
            X_new[:, idx * 2] = feature_values
            X_new[:, idx * 2 + 1] = indicator_column
        return X_new


class LabelEncoder:
    """
    Encode categorical features as integer labels.
    """

    def __init__(self):
        self.unique_labels = None
        self.label_to_index = {}

    @staticmethod
    def check_y(y):
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1:
            raise ValueError("y label should have shape like 1-D vector.")
        return y

    def fit(self, y):
        """
        Fit label encoder to a given set of labels.

        Parameters:
        -----------
        y : array-like
            Labels to encode.
        """
        y = self.check_y(y)
        self.unique_labels = np.unique(y)
        self.label_to_index = {label: i for i, label in enumerate(self.unique_labels)}
        return self

    def transform(self, y):
        """
        Transform labels to encoded integer labels.

        Parameters:
        -----------
        y : array-like (1-D vector)
            Labels to encode.

        Returns:
        --------
        encoded_labels : array-like
            Encoded integer labels.
        """
        y = self.check_y(y)
        if self.unique_labels is None:
            raise ValueError("Label encoder has not been fit yet.")
        try:
            return np.array([self.label_to_index[label] for label in y])
        except KeyError as exc:
            raise ValueError(f"Unknown label {exc.args[0]!r}") from exc

    def fit_transform(self, y):
        """Fit label encoder and return encoded labels.

        Parameters
        ----------
        y : array-like of shape (n_samples,)
            Target values.

        Returns
        -------
        y : array-like of shape (n_samples,)
            Encoded labels.
        """
        self.fit(y)
        return self.transform(y)

    def inverse_transform(self, y):
        """
        Transform integer labels to original labels.

        Parameters:
        -----------
        y : array-like
            Encoded integer labels.

        Returns:
        --------
        original_labels : array-like
            Original labels.
        """
        y = self.check_y(y)
        if self.unique_labels is None:
            raise ValueError("Label encoder has not been fit yet.")
        return np.array([self.unique_labels[i] if i in self.label_to_index.values() else "unknown" for i in y])


class ObjectiveScaler:
    """
    For label scaler in classification (binary and multiple classification)
    """

    def __init__(self, obj_name="sigmoid", ohe_scaler=None):
        """
        ohe_scaler: Need to be an instance of One-Hot-Encoder for softmax scaler (multiple classification problem)
        """
        self.obj_name = obj_name
        self.ohe_scaler = ohe_scaler

    def transform(self, data):
        if self.obj_name in ("sigmoid", "self"):
            return data
        if self.obj_name == "hinge":
            return np.where(np.asarray(data).ravel() == 0, -1, 1)
        if self.obj_name == "softmax":
            return self.ohe_scaler.transform(np.reshape(data, (-1, 1)))
        raise ValueError(f"Unknown objective scale {self.obj_name}")

    def inverse_transform(self, data):
        if self.obj_name == "self":
            return data
        if self.obj_name == "sigmoid":
            return (np.asarray(data).ravel() >= 0.5).astype(int)
        if self.obj_name == "hinge":
            return (np.asarray(data).ravel() > 0).astype(int)
        if self.obj_name == "softmax":
            return self.ohe_scaler.inverse_transform(data).ravel()
        raise ValueError(f"Unknown objective scale {self.obj_name}")


class Log1pScaler(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        # LogETransformer doesn't require fitting, so we simply return self.
        return self

    def transform(self, X):
        # Apply the natural logarithm to each element of the input data
        return np.log1p(X)

    def inverse_transform(self, X):
        # Apply the exponential function to reverse the logarithmic transformation
        return np.expm1(X)


class LogeScaler(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        # LogETransformer doesn't require fitting, so we simply return self.
        return self

    def transform(self, X):
        # Apply the natural logarithm (base e) to each element of the input data
        return np.log(X)

    def inverse_transform(self, X):
        # Apply the exponential function to reverse the logarithmic transformation
        return np.exp(X)


class SqrtScaler(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        # SqrtScaler doesn't require fitting, so we simply return self.
        return self

    def transform(self, X):
        # Apply the square root transformation to each element of the input data
        return np.sqrt(X)

    def inverse_transform(self, X):
        # Apply the square of each element to reverse the square root transformation
        return X**2


class BoxCoxScaler(TransformerMixin, BaseEstimator):
    def __init__(self, lmbda=None):
        self.lmbda = lmbda

    method = "box-cox"

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=float)
        self.transformer_ = PowerTransformer(method=self.method, standardize=False)
        if self.lmbda is None:
            self.transformer_.fit(X)
        else:
            self.transformer_.lambdas_ = np.full(X.shape[1], self.lmbda, dtype=float)
            self.transformer_.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return self.transformer_.transform(X)

    def inverse_transform(self, X):
        return self.transformer_.inverse_transform(X)


class YeoJohnsonScaler(BoxCoxScaler):
    method = "yeo-johnson"


class SinhArcSinhScaler(TransformerMixin, BaseEstimator):
    # https://stats.stackexchange.com/questions/43482/transformation-to-increase-kurtosis-and-skewness-of-normal-r-v
    def __init__(self, epsilon=0.1, delta=1.0):
        self.epsilon = epsilon
        self.delta = delta

    def fit(self, X, y=None):
        if self.delta <= 0:
            raise ValueError("delta must be positive")
        return self

    def transform(self, X):
        return np.sinh(self.delta * np.arcsinh(X) - self.epsilon)

    def inverse_transform(self, X):
        return np.sinh((np.arcsinh(X) + self.epsilon) / self.delta)


class DataTransformer(TransformerMixin, BaseEstimator):
    SUPPORTED_SCALERS = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "max-abs": MaxAbsScaler,
        "log1p": Log1pScaler,
        "loge": LogeScaler,
        "sqrt": SqrtScaler,
        "sinh-arc-sinh": SinhArcSinhScaler,
        "robust": RobustScaler,
        "box-cox": BoxCoxScaler,
        "yeo-johnson": YeoJohnsonScaler,
    }

    def __init__(self, scaling_methods=("standard",), list_dict_paras=None):
        self.scaling_methods = scaling_methods
        self.list_dict_paras = list_dict_paras

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=float, copy=True)
        methods = [self.scaling_methods] if isinstance(self.scaling_methods, str) else self.scaling_methods
        params = self.list_dict_paras
        if params is None:
            params = [None] * len(methods)
        elif isinstance(params, dict):
            params = [params]
        if not len(methods) or len(methods) != len(params):
            raise ValueError("Provide one parameter dictionary per scaling method")
        scalers = []
        for method, options in zip(methods, params):
            if method not in self.SUPPORTED_SCALERS:
                raise ValueError(f"Unknown scaling method {method}")
            scaler = self.SUPPORTED_SCALERS[method](**({} if options is None else options))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                X = scaler.fit_transform(X)
            if not np.isfinite(X).all():
                raise ValueError(f"Invalid input domain for {method}")
            scalers.append(scaler)
        self.scalers_ = scalers
        return self

    def transform(self, X):
        check_is_fitted(self, "scalers_")
        X = validate_data(self, X, reset=False, dtype=float, copy=True)
        for scaler in self.scalers_:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                X = scaler.transform(X)
            if not np.isfinite(X).all():
                raise ValueError(f"Invalid input domain for {type(scaler).__name__}")
        return X

    def inverse_transform(self, X):
        check_is_fitted(self, "scalers_")
        X = check_array(X, dtype=float, copy=True)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected number of transformed features")
        for scaler in reversed(self.scalers_):
            X = scaler.inverse_transform(X)
        return X


class Data:
    """
    The structure of our supported Data class

    Parameters
    ----------
    X : np.ndarray
        The features of your data

    y : np.ndarray
        The labels of your data
    """

    SUPPORT = {"scaler": list(DataTransformer.SUPPORTED_SCALERS.keys())}

    def __init__(self, X=None, y=None, name="Unknown"):
        self.X = X
        self.y = self.check_y(y)
        self.name = name
        self.X_train, self.y_train, self.X_test, self.y_test = None, None, None, None

    @staticmethod
    def check_y(y):
        if y is None:
            return y
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim == 1:
            y = np.reshape(y, (-1, 1))
        return y

    @staticmethod
    def scale(X, scaling_methods=("standard",), list_dict_paras=None):
        X = np.asarray(X)
        if X.ndim == 1:
            X = np.reshape(X, (-1, 1))
        if X.ndim != 2:
            raise TypeError("Invalid X data type. It should be array-like with shape (n samples, m features)")
        scaler = DataTransformer(scaling_methods=scaling_methods, list_dict_paras=list_dict_paras)
        data = scaler.fit_transform(X)
        return data, scaler

    @staticmethod
    def encode_label(y):
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1:
            raise TypeError("Invalid y data type. It should be a vector / array-like with shape (n samples,)")
        scaler = LabelEncoder()
        data = scaler.fit_transform(y)
        return data, scaler

    def split_train_test(
        self, test_size=0.2, train_size=None, random_state=41, shuffle=True, stratify=None, inplace=True
    ):
        """
        The wrapper of the split_train_test function in scikit-learn library.
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=test_size,
            train_size=train_size,
            random_state=random_state,
            shuffle=shuffle,
            stratify=stratify,
        )
        if not inplace:
            return self.X_train, self.X_test, self.y_train, self.y_test

    def set_train_test(self, X_train=None, y_train=None, X_test=None, y_test=None):
        """
        Function use to set your own X_train, y_train, X_test, y_test in case you don't want to use our split function

        Parameters
        ----------
        X_train : np.ndarray
        y_train : np.ndarray
        X_test : np.ndarray
        y_test : np.ndarray
        """
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        return self
