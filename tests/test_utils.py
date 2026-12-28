import numpy as np
import pytest
from sklearn.preprocessing import OneHotEncoder

from reflame import DataTransformer, Data
from reflame.utils import validator
from reflame.utils.data_toolkit import FeatureEngineering, ObjectiveScaler, TimeSeriesDifferencer
from reflame.utils.evaluator import get_metrics
from reflame.utils.expand_util import expand, EXPANDS


@pytest.mark.parametrize("name", DataTransformer.SUPPORTED_SCALERS)
def test_scaler_roundtrip(name):
    x = np.arange(1.0, 21.0).reshape(-1, 2)
    scaler = DataTransformer(name)
    restored = scaler.inverse_transform(scaler.fit_transform(x))
    np.testing.assert_allclose(restored, x, atol=1e-8)
    np.testing.assert_allclose(scaler.inverse_transform(scaler.transform(x[:1])), x[:1])


@pytest.mark.parametrize("name", EXPANDS)
def test_expansion_blocks(name):
    x = np.array([[-0.2, 0.8], [0.9, 0.5]])
    result = expand(x, name, 10)
    assert result.shape == (2, 20)
    np.testing.assert_allclose(result[:, :4], expand(x, name, 2))


def test_scaler_domain():
    for method in ["sqrt", "loge", "log1p"]:
        scaler = DataTransformer(method).fit([[1], [3]])
        with pytest.raises(ValueError):
            scaler.transform([[-2]])


def test_labels():
    _, encoder = Data.encode_label(["apple", "pear"])
    with pytest.raises(ValueError):
        encoder.transform(["plum"])
    ohe = OneHotEncoder().fit([["apple"], ["pear"]])
    for method in ["softmax", "sigmoid", "hinge", "self"]:
        labels = ["pear"] if method == "softmax" else [0]
        scaler = ObjectiveScaler(method, ohe)
        np.testing.assert_array_equal(scaler.inverse_transform(scaler.transform(labels)), labels)


def test_time_series_and_features():
    diff = TimeSeriesDifferencer(interval=2)
    with pytest.raises(ValueError):
        diff.inverse_difference([1])
    series = np.arange(12) ** 2
    np.testing.assert_array_equal(diff.inverse_difference(diff.difference(series)), series[2:])
    features = FeatureEngineering().create_threshold_binary_features(np.array([[0, 3]]), 2)
    np.testing.assert_array_equal(features, [[0, 1, 3, 0]])


def test_metrics_and_validation():
    assert get_metrics("regression", [1, 2], [1, 1], ["MAE"]) == {"MAE_test": 0.5}
    assert get_metrics("classification", [1, 0], [1, 0], {"AS": {}}, None) == {"AS": 1.0}
    assert validator.check_bool("flag", True)
    assert validator.check_str("var", "a", ["a", "b"]) == "a"
    assert validator.check_int("var", 1, [1, 2]) == 1
    assert validator.check_float("var", 1.5, (1, 2)) == 1.5
    with pytest.raises(ValueError):
        validator.check_int("var", 1.5)
    for check in [validator.check_tuple_float, validator.check_tuple_int]:
        assert check("var", (1, 2), [(0, 2), [1, 2]]) == (1, 2)
        with pytest.raises(ValueError):
            check("var", (1, 2), [[0, 2]])
