"""Evaluate candidates concurrently while keeping cross-validation sequential."""

from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from reflame import DataTransformer, MhaFlnnClassifier

if __name__ == "__main__":
    X, y = load_iris(return_X_y=True)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    # Choose single or swarm for sequential execution. Process workers need this main guard.
    model = MhaFlnnClassifier(
        optimizer="BaseGA",
        optimizer_paras={"epoch": 5, "pop_size": 16},
        mode="thread",
        n_workers=2,
        seed=42,
        obj_name="CEL",
    )
    pipe = make_pipeline(DataTransformer("minmax"), model)
    print(cross_val_score(pipe, X, y, cv=cv, n_jobs=1, scoring="neg_log_loss", error_score="raise"))
