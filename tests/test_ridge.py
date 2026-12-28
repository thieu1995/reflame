import numpy as np
from sklearn.datasets import load_iris
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from reflame import RidgeFlnnClassifier, RidgeFlnnRegressor


def test_quadratic_recovery():
    x = np.linspace(-1, 1, 100)[:, None]
    y = np.column_stack((x**2 + 3, 2 * x - 1))
    model = RidgeFlnnRegressor(alpha=0, n_funcs=2).fit(x, y)
    np.testing.assert_allclose(model.predict(x), y, atol=1e-10)
    np.testing.assert_allclose(model.predict(x), model.transform_X(x) @ model.coef_.T + model.intercept_)
    assert model.loss_train[0] < 1e-20


def test_ridge_labels():
    X, y = load_iris(return_X_y=True)
    model = make_pipeline(MinMaxScaler((-1, 1)), RidgeFlnnClassifier())
    model.fit(X, y)
    assert model.score(X, y) > 0.9
