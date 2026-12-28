"""Search topology and weights together, then select the size penalty by cross-validation."""

from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from reflame import MhaDeepFlnnClassifier

if __name__ == "__main__":
    X, y = make_moons(n_samples=300, noise=0.15, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    model = MhaDeepFlnnClassifier(
        architecture_candidates=[(3,), (6,), (4, 2)],
        n_funcs=2,
        obj_name="CEL",
        optimizer="OriginalGWO",
        optimizer_paras={"epoch": 20, "pop_size": 16},
        seed=42,
        mode="thread",
        n_workers=2,
    )
    pipe = Pipeline([("scale", MinMaxScaler((-1, 1))), ("model", model)])
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    search = GridSearchCV(
        pipe,
        {"model__complexity_penalty": [0.0, 0.001]},
        cv=cv,
        scoring="neg_log_loss",
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_.named_steps["model"]
    print("Selected penalty", search.best_params_["model__complexity_penalty"])
    print("Refitted widths", best.hidden_sizes_, "parameters", best.n_parameters_)
    print("Validation log loss", -search.best_score_)
    print("Test log loss", -search.score(X_test, y_test))
