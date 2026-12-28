"""Let Mealpy select depth, layer widths and expansion order for regression."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from reflame import MhaDeepFlnnRegressor

X = np.linspace(-2, 2, 240).reshape(-1, 1)
y = np.sin(2 * X[:, 0]) + 0.1 * X[:, 0]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

model = MhaDeepFlnnRegressor(
    hidden_layers_range=(1, 3),
    neurons_range=(2, 6),  # Each active layer can have a different width.
    n_funcs_range=(1, 4),
    complexity_penalty=0.0001,
    obj_name="RMSE",
    optimizer="OriginalGWO",
    optimizer_paras={"epoch": 80, "pop_size": 40},
    seed=42,
)
pipe = make_pipeline(MinMaxScaler((-1, 1)), model)
pipe.fit(X_train, y_train)
print("Depth", model.n_hidden_layers_, "widths", model.hidden_sizes_)
print("Expansion order", model.n_funcs_, "parameters", model.n_parameters_)
print("Test R²", pipe.score(X_test, y_test))
