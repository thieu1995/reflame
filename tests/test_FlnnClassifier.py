import numpy as np
from reflame import FlnnClassifier


def test_FlnnClassifier_class():
    rng = np.random.default_rng(42)
    X = rng.random((100, 6))
    y = rng.integers(0, 2, size=100)

    model = FlnnClassifier(
        expand_name="chebyshev",
        n_funcs=4,
        act_name="softmax",
        obj_name="BCEL",
        max_epochs=5,
        batch_size=32,
        optimizer="SGD",
        seed=42,
    )
    model.fit(X, y)
    pred = model.predict(X)
    assert pred.shape == y.shape
    assert set(pred) <= {0, 1}
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1, atol=1e-6)
