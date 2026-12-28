"""Fit the weights and biases of a fixed two-hidden-layer FLNN with Mealpy."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from reflame import MhaDeepFlnnRegressor

X = np.linspace(-2, 2, 240).reshape(-1, 1)
y = np.sin(2 * X[:, 0]) + 0.1 * X[:, 0]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

model = MhaDeepFlnnRegressor(
    hidden_sizes=(4, 2),
    n_funcs=2,
    obj_name="RMSE",
    optimizer="OriginalGWO",
    optimizer_paras={"epoch": 50, "pop_size": 24},
    seed=42,
)
pipe = make_pipeline(MinMaxScaler((-1, 1)), model)
pipe.fit(X_train, y_train)
print("Hidden widths", model.hidden_sizes_, "parameters", model.n_parameters_)
print("Test R²", pipe.score(X_test, y_test))
