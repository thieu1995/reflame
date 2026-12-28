import numpy as np
from reflame import FlnnRegressor


def test_FlnnRegressor_class():
    rng = np.random.default_rng(42)
    X = rng.uniform(low=0.0, high=1.0, size=(100, 5))
    noise = rng.normal(loc=0.0, scale=0.1, size=(100, 5))
    y = 2 * X + 1 + noise

    model = FlnnRegressor(
        expand_name="chebyshev",
        n_funcs=4,
        act_name="none",
        obj_name="MSE",
        max_epochs=5,
        batch_size=32,
        optimizer="SGD",
        seed=42,
    )
    model.fit(X, y)

    pred = model.predict(X)
    assert pred.shape == y.shape
    assert np.isfinite(pred).all()
