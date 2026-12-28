from reflame import Data, MhaFlnnClassifier
from sklearn.datasets import load_breast_cancer


# Load data object
X, y = load_breast_cancer(return_X_y=True)
data = Data(X, y)

# Split train and test
data.split_train_test(test_size=0.2, random_state=2, inplace=True, shuffle=True, stratify=y)
print(data.X_train.shape, data.X_test.shape)

# Scaling dataset
data.X_train, scaler_X = data.scale(data.X_train, scaling_methods=("standard", "minmax"))
data.X_test = scaler_X.transform(data.X_test)

data.y_train = data.y_train.ravel()
data.y_test = data.y_test.ravel()

# Create model
opt_paras = {"name": "GA", "epoch": 5, "pop_size": 16}
print(MhaFlnnClassifier.SUPPORTED_CLS_OBJECTIVES)
model = MhaFlnnClassifier(
    expand_name="chebyshev",
    n_funcs=4,
    act_name="softmax",
    obj_name="NPV",
    optimizer="BaseGA",
    optimizer_paras=opt_paras,
    seed=42,
)

# Train the model
model.fit(X=data.X_train, y=data.y_train)

# Test the model
y_pred = model.predict_proba(data.X_test)
print(y_pred[:5])

# Calculate some metrics
print(model.score(X=data.X_test, y=data.y_test, method="AS"))
print(model.scores(X=data.X_test, y=data.y_test, list_methods=["PS", "RS", "NPV", "F1S", "F2S"]))
print(model.evaluate(y_true=data.y_test, y_pred=y_pred, list_metrics=["F2S", "CKS", "FBS"]))
