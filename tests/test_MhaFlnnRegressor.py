import numpy as np
from reflame import MhaFlnnRegressor


def test_MhaFlnnRegressor_class():
    rng = np.random.default_rng(42)
    X = rng.uniform(low=0.0, high=1.0, size=(100, 5))
    noise = rng.normal(loc=0.0, scale=0.1, size=(100, 5))
    y = 2 * X + 1 + noise

    opt_paras = {"name": "GA", "epoch": 2, "pop_size": 10}
    model = MhaFlnnRegressor(
        expand_name="chebyshev",
        n_funcs=3,
        act_name="none",
        obj_name="RMSE",
        optimizer="BaseGA",
        optimizer_paras=opt_paras,
        seed=42,
    )
    model.fit(X, y)

    pred = model.predict(X)
    assert pred.shape == y.shape
    assert np.isfinite(pred).all()
