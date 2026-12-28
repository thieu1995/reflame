"""Select the expansion order and ridge penalty on training folds only."""

from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from reflame import RidgeFlnnClassifier

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
pipe = Pipeline([("scale", MinMaxScaler((-1, 1))), ("model", RidgeFlnnClassifier())])
search = GridSearchCV(pipe, {"model__alpha": [0.1, 1.0], "model__n_funcs": [1, 2, 3]}, cv=5)
search.fit(X_train, y_train)
print(search.best_params_, search.score(X_test, y_test))
