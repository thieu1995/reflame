"""Verify the mapping between the mixed Mealpy vector and the fitted deep network."""

import os
import pickle

import numpy as np
import pytest
from sklearn.metrics import log_loss

from reflame import MhaDeepFlnnClassifier, MhaDeepFlnnRegressor

X = np.random.default_rng(42).uniform(-1, 1, (48, 2))
Y = np.column_stack((X[:, 0] * X[:, 1], X[:, 1] ** 2))
LABELS = np.where(X[:, 0] > 0, "red", "blue")
BUDGET = {"epoch": 3, "pop_size": 10}


def test_fixed_network_uses_every_layer_and_target():
    model = MhaDeepFlnnRegressor(
        hidden_sizes=(3, 2), n_funcs=2, seed=5, optimizer_paras=BUDGET, obj_weights=[1, 3], expand_name="legendre"
    ).fit(X, Y, lb=-0.4, ub=0.4)
    assert model.hidden_sizes_ == (3, 2)
    assert model.n_parameters_ == 5 * 3 + 7 * 2 + 5 * 2
    params = model.optimizer_.g_best.solution
    layers = model.network_.get_weights()
    assert [layer["w"].shape for layer in layers] == [(4, 3), (6, 2), (4, 2)]
    flattened = np.concatenate([layer[key].ravel() for layer in layers for key in ("w", "b")])
    np.testing.assert_array_equal(flattened, params)
    assert params.size == model.n_parameters_
    assert np.max(np.abs(params)) <= 0.4
    # Compute independently from the raw solution, including both hidden biases.
    features = np.hstack((X, (3 * X**2 - 1) / 2))
    offset = 0
    for width in (3, 2, 2):
        end = offset + features.shape[1] * width
        out = features @ params[offset:end].reshape(-1, width) + params[end : end + width]
        offset = end + width
        hidden = np.tanh(out)
        features = np.hstack((hidden, 2 * hidden**2 - 1))
    np.testing.assert_allclose(model.predict(X), out, atol=1e-12)
    mse = np.mean((Y - out) ** 2, axis=0)
    assert model.loss_train_[-1] == pytest.approx((mse[0] + 3 * mse[1]) / 4)


@pytest.mark.parametrize("metric", ["CEL", "AS"])
def test_joint_search_penalty_and_decoding(metric):
    choices = ((4, 3), (2,))
    model = MhaDeepFlnnClassifier(
        architecture_candidates=choices,
        complexity_penalty=1.0,
        obj_name=metric,
        seed=42,
        optimizer_paras=BUDGET,
        lb=-0.5,
        ub=0.5,
    ).fit(X, LABELS)
    problem = model.optimizer_.problem
    best = model.optimizer_.g_best
    decoded = problem.decode_solution(best.solution)
    assert choices[decoded["architecture"]] == model.hidden_sizes_ == (2,)
    assert model.n_parameters_ == 5 * 2 + 5 * 2
    assert decoded["weights"].size == 5 * 4 + 9 * 3 + 7 * 2
    assert problem.obj_func is None
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    raw = log_loss(LABELS, proba) if metric == "CEL" else model.score(X, LABELS)
    assert model.score(X, LABELS, metric) == pytest.approx(raw)
    expected = raw + (1 if metric == "CEL" else -1) * model.n_parameters_
    assert best.target.fitness == pytest.approx(expected)
    assert model.loss_train_[-1] == pytest.approx(expected)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict_proba(X), proba)


@pytest.mark.parametrize("mode", ["single", "swarm", "thread", "process"])
def test_joint_repeated_fit(mode):
    if mode == "process" and (os.cpu_count() or 1) < 3:
        pytest.skip("Mealpy needs three logical CPUs for two process workers")
    model = MhaDeepFlnnRegressor(
        architecture_candidates=[(2,), (3, 2)],
        seed=18,
        optimizer="BaseGA",
        optimizer_paras={"epoch": 1, "pop_size": 10},
        mode=mode,
        n_workers=2,
    )
    pred = model.fit(X, Y).predict(X)
    assert model.optimizer_.mode == mode
    widths = model.hidden_sizes_
    np.testing.assert_array_equal(pred, model.fit(X, Y).predict(X))
    assert model.hidden_sizes_ == widths


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hidden_sizes": ()},
        {"hidden_sizes": (1.5,)},
        {"hidden_sizes": (True,)},
        {"architecture_candidates": []},
        {"architecture_candidates": (4, 2)},
        {"architecture_candidates": [(2,), (1, 0)]},
        {"complexity_penalty": -1},
        {"complexity_penalty": np.nan},
        {"lb": [0, 1]},
        {"ub": -2},
    ],
)
def test_bad_configuration(kwargs):
    with pytest.raises(ValueError):
        MhaDeepFlnnRegressor(**kwargs, optimizer_paras=BUDGET).fit(X, Y)
