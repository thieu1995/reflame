"""Tune both preprocessing and FLNN on training folds, keeping targets in original units."""

from sklearn.compose import TransformedTargetRegressor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from reflame import DataTransformer, FlnnRegressor

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)
pipe = Pipeline(
    [
        ("scale", DataTransformer("minmax")),
        ("model", FlnnRegressor(max_epochs=20, optimizer="Adam", optimizer_paras={"lr": 0.01}, seed=42)),
    ]
)
estimator = TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())
grid = {"regressor__model__expand_name": ["chebyshev", "legendre"], "regressor__model__n_funcs": [1, 3]}
cv = KFold(n_splits=3, shuffle=True, random_state=42)
search = GridSearchCV(estimator, grid, cv=cv, scoring="neg_root_mean_squared_error", error_score="raise")
search.fit(X_train, y_train)
print("Best parameters", search.best_params_)
print("Validation RMSE", -search.best_score_)
print("Test RMSE", -search.score(X_test, y_test))
