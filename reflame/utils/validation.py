"""Compatibility with scikit-learn versions predating public validate_data."""

try:
    from sklearn.utils.validation import validate_data
except ImportError:

    def validate_data(estimator, *args, **kwargs):
        return estimator._validate_data(*args, **kwargs)
