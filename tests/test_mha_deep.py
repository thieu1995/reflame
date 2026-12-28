"""Verify the mapping between the mixed Mealpy vector and the fitted deep network."""

import os
import pickle

import numpy as np
import pytest
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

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
@pytest.mark.parametrize(
    "topology",
    [
        {"architecture_candidates": [(2,), (3, 2)]},
        {"hidden_layers_range": (1, 3), "neurons_range": (2, 5), "n_funcs_range": (1, 3)},
    ],
    ids=["candidates", "ranges"],
)
def test_joint_repeated_fit(mode, topology):
    if mode == "process" and (os.cpu_count() or 1) < 3:
        pytest.skip("Mealpy needs three logical CPUs for two process workers")
    model = MhaDeepFlnnRegressor(
        **topology,
        seed=18,
        optimizer="BaseGA",
        optimizer_paras={"epoch": 1, "pop_size": 10},
        mode=mode,
        n_workers=2,
    )
    pred = model.fit(X, Y).predict(X)
    assert model.optimizer_.mode == mode
    widths, degree = model.hidden_sizes_, model.n_funcs_
    np.testing.assert_array_equal(pred, model.fit(X, Y).predict(X))
    assert (model.hidden_sizes_, model.n_funcs_) == (widths, degree)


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


@pytest.mark.parametrize("estimator", [MhaDeepFlnnRegressor, MhaDeepFlnnClassifier])
def test_range_search_matches_best_solution(estimator):
    classification = estimator is MhaDeepFlnnClassifier
    targets = LABELS if classification else Y
    widths = [(3, 5), (2, 4), (1, 2)]
    model = estimator(
        hidden_layers_range=(1, 3),
        neurons_range=widths,
        n_funcs_range=(1, 4),
        expand_name="legendre",
        n_funcs=7,
        complexity_penalty=0.001,
        optimizer_paras=BUDGET,
        seed=35,
    ).fit(X, targets)
    opt = model.optimizer_
    decoded = opt.problem.decode_solution(opt.g_best.solution)
    assert 1 <= model.n_hidden_layers_ == decoded["hidden_layers"] <= 3
    assert model.hidden_sizes_ == tuple(decoded["neurons"][: model.n_hidden_layers_])
    assert 1 <= model.n_funcs_ == decoded["n_funcs"] <= 4
    assert model.get_params()["n_funcs"] == 7
    assert model.get_params()["neurons_range"] == widths
    k = model.n_funcs_
    expected = np.polynomial.legendre.legvander(X, k)[:, :, 1:].transpose(0, 2, 1).reshape(len(X), -1)
    np.testing.assert_allclose(model.transform_X(X), expected, atol=1e-12)

    # Rebuild the network from the active prefix of the best vector.
    features = expected
    offset = 0
    for i, width in enumerate((*model.hidden_sizes_, 2)):
        if i < model.n_hidden_layers_:
            assert widths[i][0] <= width <= widths[i][1]
        split = offset + features.shape[1] * width
        out = (
            features @ decoded["weights"][offset:split].reshape(-1, width)
            + decoded["weights"][split : split + width]
        )
        offset = split + width
        hidden = np.polynomial.chebyshev.chebvander(np.tanh(out), k)
        features = hidden[:, :, 1:].transpose(0, 2, 1).reshape(len(X), -1)
    assert offset == model.n_parameters_
    if classification:
        prob = np.exp(out) / np.exp(out).sum(axis=1, keepdims=True)
        np.testing.assert_allclose(model.predict_proba(X), prob, atol=1e-12)
        value = log_loss(targets, prob)
    else:
        np.testing.assert_allclose(model.predict(X), out, atol=1e-12)
        value = np.mean((targets - out) ** 2)
    assert model.loss_train_[-1] == pytest.approx(value + 0.001 * offset)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))


def test_range_extremes_and_inactive_coordinates():
    # A narrow second layer reduces the total size when there are many targets.
    model = MhaDeepFlnnRegressor(
        hidden_layers_range=(1, 2),
        neurons_range=[(3, 5), (1, 1)],
        n_funcs_range=(1, 3),
        seed=3,
        optimizer_paras=BUDGET,
    ).fit(X, np.tile(Y, (1, 5)))
    size = (2 * 3 + 1) * 5 + (5 * 3 + 1) * 10
    assert model.optimizer_.problem.n_dims == 4 + size
    _, decode = model._search_space(6, -1, 1)
    solution = np.linspace(-0.2, 0.2, size + 4)
    solution[:4] = [1, 5, 1, 3]
    assert decode(solution).n_parameters == size
    solution[:4] = [2, 3, 1, 1]
    small = decode(solution)
    assert small.degree == 1
    assert small.n_parameters == 3 * 3 + 4 * 1 + 2 * 10
    expected = small.predict(X)
    solution[4 + small.n_parameters :] = 0.9
    np.testing.assert_array_equal(decode(solution).predict(X), expected)


def test_degree_only_search_and_refit():
    model = MhaDeepFlnnRegressor(
        architecture_candidates=[(3,), (2, 2)],
        n_funcs_range=(3, 3),
        n_funcs=1,
        seed=0,
        optimizer_paras=BUDGET,
        obj_name="AR2",
    ).fit(X, Y[:, 0])
    assert model.hidden_sizes_ in model.architecture_candidates
    assert model.n_funcs_ == 3
    assert model.loss_train_[-1] == pytest.approx(model.score(X, Y[:, 0], "AR2"))
    model.set_params(architecture_candidates=None, n_funcs_range=None, hidden_sizes=(2,)).fit(X, Y[:, 0])
    assert model.n_funcs_ == 1
    assert model.hidden_sizes_ == (2,)
    assert model.transform_X(X).shape == X.shape


def test_partial_ranges():
    model = MhaDeepFlnnClassifier(
        hidden_layers_range=(2, 3),
        hidden_sizes=(4,),
        seed=4,
        optimizer_paras=BUDGET,
    ).fit(X, LABELS)
    assert model.hidden_sizes_ in ((4, 4), (4, 4, 4))
    model.set_params(hidden_layers_range=None, hidden_sizes=(4, 4), neurons_range=[(3, 3), (2, 2)]).fit(X, LABELS)
    assert model.hidden_sizes_ == (3, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hidden_layers_range": (0, 2)},
        {"hidden_layers_range": (3, 2)},
        {"hidden_layers_range": (1.5, 2)},
        {"neurons_range": (True, 3)},
        {"neurons_range": (2, 1)},
        {"neurons_range": []},
        {"neurons_range": (2, 4), "hidden_sizes": ()},
        {"hidden_layers_range": (1, 2), "neurons_range": [(1, 3)]},
        {"hidden_layers_range": (1, 3), "hidden_sizes": (1, 2)},
        {"n_funcs_range": (1, 11)},
        {"n_funcs_range": (0, 2)},
        {"n_funcs_range": 3},
        {"architecture_candidates": [(2,)], "neurons_range": (1, 3)},
        {"architecture_candidates": [(2,)], "hidden_layers_range": (1, 2)},
    ],
)
def test_bad_ranges(kwargs):
    with pytest.raises(ValueError):
        MhaDeepFlnnClassifier(**kwargs, optimizer_paras=BUDGET).fit(X, LABELS)


def test_range_search_in_pipeline():
    estimator = MhaDeepFlnnClassifier(
        hidden_layers_range=(1, 3), neurons_range=(2, 5), seed=42, optimizer_paras=BUDGET
    )
    pipe = Pipeline([("scale", MinMaxScaler((-1, 1))), ("model", estimator)])
    search = GridSearchCV(
        pipe, {"model__n_funcs_range": [(1, 2), (3, 4)]}, scoring="neg_log_loss", cv=3, error_score="raise"
    ).fit(X, LABELS)
    fitted = search.best_estimator_.named_steps["model"]
    low, high = search.best_params_["model__n_funcs_range"]
    assert low <= fitted.n_funcs_ <= high
    assert 1 <= fitted.n_hidden_layers_ <= 3
    assert all(2 <= n <= 5 for n in fitted.hidden_sizes_)
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()
    assert estimator.n_funcs_range is None
