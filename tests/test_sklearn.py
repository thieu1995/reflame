"""Run scikit-learn's estimator checks with bounded, seeded training budgets."""

import pytest
from sklearn.utils.estimator_checks import check_estimator

from reflame import (
    DataTransformer,
    DeepFlnnClassifier,
    DeepFlnnRegressor,
    FlnnClassifier,
    FlnnRegressor,
    MhaFlnnClassifier,
    MhaFlnnRegressor,
    RidgeFlnnClassifier,
    RidgeFlnnRegressor,
)


@pytest.mark.parametrize(
    "estimator",
    [
        DataTransformer(),
        RidgeFlnnRegressor(),
        RidgeFlnnClassifier(),
        FlnnClassifier(max_epochs=20, seed=2, optimizer="Adam", optimizer_paras={"lr": 0.01}),
        FlnnRegressor(n_funcs=1, max_epochs=30, seed=2, optimizer="Adam", optimizer_paras={"lr": 0.03}),
        DeepFlnnClassifier(max_epochs=20, seed=2, optimizer_paras={"lr": 0.01}),
        DeepFlnnRegressor(max_epochs=20, seed=2, optimizer_paras={"lr": 0.01}),
        MhaFlnnClassifier(
            n_funcs=1, seed=2, optimizer="OriginalGWO", optimizer_paras={"epoch": 15, "pop_size": 20}
        ),
        MhaFlnnRegressor(
            n_funcs=1, seed=2, optimizer="OriginalGWO", optimizer_paras={"epoch": 30, "pop_size": 30}
        ),
    ],
    ids=lambda est: type(est).__name__,
)
def test_sklearn_contract(estimator):
    check_estimator(estimator)
