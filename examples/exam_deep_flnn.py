"""Keep validation and test data out of scaler fitting."""

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from reflame import DeepFlnnClassifier

X, y = make_moons(n_samples=500, noise=0.15, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=7)
scaler = MinMaxScaler((-1, 1)).fit(X_fit)
models = []
for widths in [(12,), (12, 6)]:
    model = DeepFlnnClassifier(hidden_sizes=widths, n_funcs=2, max_epochs=40, seed=42)
    model.fit(scaler.transform(X_fit), y_fit)
    models.append(model)
best = max(models, key=lambda fitted: fitted.score(scaler.transform(X_val), y_val))
print(best.hidden_sizes, best.score(scaler.transform(X_test), y_test))
