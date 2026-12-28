from reflame import MhaFlnnClassifier, Data
from sklearn.datasets import make_classification


# Create a multi-class classification dataset with 4 classes
X, y = make_classification(
    n_samples=300,  # Total number of data points
    n_features=7,  # Number of features
    n_informative=3,  # Number of informative features
    n_redundant=0,  # Number of redundant features
    n_classes=4,  # Number of classes
    random_state=42,
)
data = Data(X, y, name="RandomData")
data.split_train_test(test_size=0.2, random_state=2, stratify=y)

data.X_train, scaler = data.scale(data.X_train, "minmax")
data.X_test = scaler.transform(data.X_test)
data.y_train = data.y_train.ravel()

opt_paras = {"name": "GA", "epoch": 5, "pop_size": 16}
model = MhaFlnnClassifier(
    expand_name="chebyshev",
    n_funcs=4,
    act_name="sigmoid",
    obj_name="NPV",
    optimizer="BaseGA",
    optimizer_paras=opt_paras,
    seed=42,
)
model.fit(data.X_train, data.y_train, lb=(-10.0,), ub=(10.0,))
y_pred = model.predict(data.X_test)

# Get parameters for model
print(model.get_params())

# Get weights of neural network
print(model.network.get_weights())
