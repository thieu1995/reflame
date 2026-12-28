import os
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from mealpy import GA
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.metrics import accuracy_score, log_loss, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline

from reflame import MhaDeepFlnnClassifier, MhaDeepFlnnRegressor
from reflame import DeepFlnnRegressor, DeepFlnnClassifier
from reflame import RidgeFlnnRegressor, RidgeFlnnClassifier
from reflame import DataTransformer, FlnnClassifier, FlnnRegressor, MhaFlnnClassifier, MhaFlnnRegressor

X = pd.DataFrame(np.random.default_rng(13).uniform(-1, 1, (60, 3)), columns=list("abc"))
Y = X.a + X.b**2
LABELS = pd.Series(np.tile(["alpha", "gamma", "beta"], 20))
OPTIONS = {"epoch": 2, "pop_size": 10}
MODELS = [
    MhaDeepFlnnRegressor(n_funcs=4, architecture_candidates=((3,), (2, 2)), optimizer_paras=OPTIONS, seed=0),
    MhaDeepFlnnClassifier(n_funcs=4, architecture_candidates=((3,), (2, 2)), optimizer_paras=OPTIONS, seed=0),
    DeepFlnnRegressor(max_epochs=3, seed=0),
    DeepFlnnClassifier(max_epochs=3, seed=0),
    RidgeFlnnRegressor(),
    RidgeFlnnClassifier(),
    FlnnRegressor(max_epochs=3, seed=0),
    FlnnClassifier(max_epochs=3, seed=0),
    MhaFlnnRegressor(optimizer_paras=OPTIONS, seed=0),
    MhaFlnnClassifier(optimizer_paras=OPTIONS, seed=0, obj_name="CEL"),
]


@pytest.mark.parametrize("model", MODELS)
def test_estimator(model):
    model = clone(model)
    y = LABELS if is_classifier(model) else Y
    with pytest.raises(NotFittedError):
        model.predict(X)
    assert model.fit(X, y) is model
    assert model.n_features_in_ == X.shape[1]
    with pytest.raises(ValueError):
        model.predict(X[["b", "a", "c"]])
    pred = model.predict(X)
    assert pred.shape == (len(y),)
    assert model.predict(X[:1]).shape == (1,)
    assert model.transform_X(X[:1]).shape == (1, 12)
    np.testing.assert_array_equal(pred, model.fit(X, y).predict(X))
    np.testing.assert_array_equal(pred, pickle.loads(pickle.dumps(model)).predict(X))
    if is_classifier(model):
        proba = model.predict_proba(X)
        assert proba.shape == (len(y), 3)
        np.testing.assert_allclose(proba[:1], model.predict_proba(X[:1]), atol=1e-6)
        np.testing.assert_array_equal(model.classes_[proba.argmax(axis=1)], pred)
        assert model.score(X, y) == accuracy_score(y, pred)
        scores = model.scores(X, y, ["CEL", "F1S", "ECE", "AS", "BAS", "BSL"])
        assert scores["CEL"] == pytest.approx(log_loss(y, proba), abs=1e-6)
        assert scores["AS"] == model.score(X, y)
    else:
        assert model.score(X, y) == pytest.approx(r2_score(y, pred))
        assert model.score(X, y, method="RMSE") == pytest.approx(np.sqrt(np.mean((pred - y) ** 2)))
    pipe = make_pipeline(DataTransformer("minmax"), clone(model))
    search = GridSearchCV(pipe, {pipe.steps[-1][0] + "__n_funcs": [1, 2]}, cv=2, error_score="raise")
    search.fit(X, y)
    assert np.isfinite(search.best_score_)
    assert np.isfinite(cross_val_score(pipe, X, y, cv=2, error_score="raise")).all()


@pytest.mark.parametrize("mode", ["single", "swarm", "thread", "process"])
def test_modes(mode):
    if mode == "process" and (os.cpu_count() or 1) < 3:
        pytest.skip("Mealpy needs three logical CPUs for two process workers")
    model = MhaFlnnRegressor(optimizer=GA.BaseGA(**OPTIONS), seed=12, mode=mode, n_workers=2)
    first = model.fit(X, Y, lb=np.array([-1]), ub=[1]).predict(X)
    assert model.optimizer_.mode == mode
    assert model.optimizer_ is not model.optimizer
    assert model.loss_train_[-1] == pytest.approx(np.mean((first - Y) ** 2))
    np.testing.assert_array_equal(first, model.fit(X, Y).predict(X))
    assert not np.array_equal(first, model.set_params(seed=13).fit(X, Y).predict(X))


def test_validation_and_local_randomness():
    model = FlnnClassifier(max_epochs=8, seed=7, validation_fraction=0.2, patience=2, optimizer_paras={"lr": 0.0})
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    first = model.fit(X, LABELS).predict_proba(X)
    assert model.best_epoch_ == 1
    assert model.n_iter_ == len(model.loss_validation_) == 3
    np.testing.assert_array_equal(first, model.fit(X, LABELS).predict_proba(X))
    assert torch.equal(torch_state, torch.get_rng_state())
    np.testing.assert_array_equal(numpy_state[1], np.random.get_state()[1])
    assert not np.array_equal(first, model.set_params(seed=8).fit(X, LABELS).predict_proba(X))


@pytest.mark.parametrize("bad", [0, 11, 1.5])
def test_bad_inputs(bad):
    with pytest.raises(ValueError):
        FlnnRegressor(n_funcs=bad).fit(X, Y)
    with pytest.raises(ValueError):
        FlnnClassifier().fit(X, Y)
    with pytest.raises(ValueError):
        MhaFlnnRegressor().fit([[np.nan]], [bad])


def test_transforms():
    transformer = DataTransformer(("yeo-johnson", "standard"))
    np.testing.assert_allclose(transformer.inverse_transform(transformer.fit_transform(X)), X, atol=1e-7)
    transformer.set_params(scaling_methods="box-cox")
    np.testing.assert_allclose(transformer.inverse_transform(transformer.fit_transform(X + 2)), X + 2)
    with pytest.raises(ValueError):
        DataTransformer(["minmax", "loge"], [{}]).fit(X)


def test_weighted_multioutput_and_files(tmp_path):
    targets = np.column_stack((Y, -Y))
    model = MhaFlnnRegressor(optimizer_paras=OPTIONS, obj_weights=[1, 3], seed=2).fit(X, targets)
    mse = np.mean((targets - model.predict(X)) ** 2, axis=0)
    assert model.loss_train[-1] == pytest.approx(np.average(mse, weights=[1, 3]))
    model.save_model(tmp_path)
    model.save_metrics(targets, model.predict(X), save_path=tmp_path)
    model.save_y_predicted(X, targets, tmp_path)
    model.save_loss_train(tmp_path)
    assert pd.read_csv(tmp_path / "y_predicted.csv").shape == (60, 4)
    np.testing.assert_array_equal(model.predict(X), model.load_model(tmp_path).predict(X))


def test_binary_labels_and_metrics():
    y = np.where(Y > 0.4, 17, -8)
    model = FlnnClassifier(obj_name="BCEL", max_epochs=4, seed=2).fit(X, y)
    assert model.classes_.tolist() == [-8, 17]
    p = model.predict_proba(X)
    assert model.score(X, y, "CEL") == pytest.approx(log_loss(y, p))
    assert model.score(X, y, "BSL") == pytest.approx(np.mean((p[:, 1] - (y == 17)) ** 2))
    with pytest.raises(ValueError, match="predict_proba"):
        model.evaluate(y, model.predict(X), ["CEL"])


def test_basis_values():
    from reflame.utils.expand_util import expand

    x = np.array([[0.5]])
    np.testing.assert_allclose(expand(x, "gegenbauer", 3), [[1, 0, -1]], atol=1e-12)
    np.testing.assert_allclose(expand(x, "legendre", 10)[0, -1], -0.18822860717773438)
    np.testing.assert_allclose(expand(x, "laguerre", 2), [[0.5, 0.125]])


def test_registered_objectives():
    X_positive = X + 2
    reg = RidgeFlnnRegressor().fit(X_positive, Y + 2)
    cls = RidgeFlnnClassifier().fit(X_positive, LABELS)
    for model, y, metrics in [
        (reg, Y + 2, MhaFlnnRegressor.SUPPORTED_REG_OBJECTIVES),
        (cls, LABELS, MhaFlnnClassifier.SUPPORTED_CLS_OBJECTIVES),
    ]:
        results = model.scores(X_positive, y, list(metrics))
        assert set(results) == set(metrics)
        assert np.isfinite(list(results.values())).all()


def test_mha_bounds():
    model = MhaFlnnRegressor(seed=3, optimizer_paras=OPTIONS, lb=2, ub=3)
    model.fit(X, Y)
    assert np.all(model.optimizer_.g_best.solution >= 2)
    model.fit(X, Y, lb=-3, ub=-2)
    assert np.all(model.optimizer_.g_best.solution <= -2)
    assert model.lb == 2
    with pytest.raises(ValueError):
        model.fit(X, Y, lb=1, ub=0)
