
<p align="center">
<img style="max-width:100%;" src="https://thieu1995.github.io/post/2023-08/reflame.png" alt="Reflame"/>
</p>


---

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/reflame?logo=github)](https://github.com/thieu1995/reflame/releases)
[![Wheel](https://img.shields.io/pypi/wheel/reflame.svg)](https://pypi.org/project/reflame/)
[![PyPI version](https://badge.fury.io/py/reflame.svg)](https://badge.fury.io/py/reflame)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/reflame.svg?logo=python)
![PyPI - Status](https://img.shields.io/pypi/status/reflame.svg)
![PyPI - Downloads](https://img.shields.io/pypi/dm/reflame.svg)
[![Downloads](https://static.pepy.tech/badge/reflame)](https://pepy.tech/projects/reflame)
[![Tests & Publishes to PyPI](https://github.com/thieu1995/reflame/actions/workflows/publish-package.yaml/badge.svg)](https://github.com/thieu1995/reflame/actions/workflows/publish-package.yaml)
![GitHub Release Date](https://img.shields.io/github/release-date/thieu1995/reflame.svg)
[![Documentation Status](https://readthedocs.org/projects/reflame/badge/?version=latest)](https://reflame.readthedocs.io/en/latest/?badge=latest)
[![Chat](https://img.shields.io/badge/Chat-on%20Telegram-blue)](https://t.me/+fRVCJGuGJg1mNDg1)
![GitHub contributors](https://img.shields.io/github/contributors/thieu1995/reflame.svg)
[![GitTutorial](https://img.shields.io/badge/PR-Welcome-%23FF8300.svg?)](https://git-scm.com/book/en/v2/GitHub-Contributing-to-a-Project)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10067995.svg)](https://doi.org/10.5281/zenodo.10067995)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)


Reflame (REvolutionizing Functional Link Artificial neural networks by MEtaheuristic algorithms) is a Python library that 
implements a framework for training Functional Link Neural Network (FLNN) networks using Metaheuristic Algorithms. It 
provides a comparable alternative to the traditional FLNN network and is compatible with the Scikit-Learn library. 
With Reflame, you can perform searches and hyperparameter tuning using the functionalities provided by the Scikit-Learn library.

* **Free software:** GNU General Public License (GPL) V3 license
* **Estimators**: FlnnRegressor, FlnnClassifier, MhaFlnnRegressor, MhaFlnnClassifier, RidgeFlnnRegressor, RidgeFlnnClassifier, DeepFlnnRegressor, DeepFlnnClassifier, MhaDeepFlnnRegressor, MhaDeepFlnnClassifier
* **Total Official Metaheuristic-based Flnn Regression**: > 200 Models 
* **Total Official Metaheuristic-based Flnn Classification**: > 200 Models
* **PerMetrics 2.2.0 objectives**: 55 regression and 28 classification names, including aliases
* **Documentation:** https://reflame.readthedocs.io
* **Python versions:** >= 3.8.x
* **Dependencies:** numpy, scipy, scikit-learn, pandas, mealpy >= 3.1.0, permetrics >= 2.2.0, torch


# Citation Request 

If you want to understand how Metaheuristic is applied to Functional Link Neural Network, you need to read the paper 
titled "A resource usage prediction system using functional-link and genetic algorithm neural network for multivariate cloud metrics". 
The paper can be accessed at the following [this link](https://doi.org/10.1109/SOCA.2018.00014)


Please include these citations if you plan to use this library:

```code
@software{nguyen_van_thieu_2023_10067995,
  author       = {Nguyen Van Thieu},
  title        = {Revolutionizing Functional Link Neural Network by Metaheuristic Algorithms: reflame - A Python Library},
  month        = 11,
  year         = 2023,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.10067995},
  url          = {https://github.com/thieu1995/reflame}
}

@article{van2023mealpy,
  title={MEALPY: An open-source library for latest meta-heuristic algorithms in Python},
  author={Van Thieu, Nguyen and Mirjalili, Seyedali},
  journal={Journal of Systems Architecture},
  year={2023},
  publisher={Elsevier},
  doi={10.1016/j.sysarc.2023.102871}
}

@inproceedings{nguyen2019building,
	author = {Thieu Nguyen and Binh Minh Nguyen and Giang Nguyen},
	booktitle = {International Conference on Theory and Applications of Models of Computation},
	organization = {Springer},
	pages = {501--517},
	title = {Building Resource Auto-scaler with Functional-Link Neural Network and Adaptive Bacterial Foraging Optimization},
	year = {2019},
	url={https://doi.org/10.1007/978-3-030-14812-6_31},
	doi={10.1007/978-3-030-14812-6_31}
}

@inproceedings{nguyen2018resource,
	author = {Thieu Nguyen and Nhuan Tran and Binh Minh Nguyen and Giang Nguyen},
	booktitle = {2018 IEEE 11th Conference on Service-Oriented Computing and Applications (SOCA)},
	organization = {IEEE},
	pages = {49--56},
	title = {A Resource Usage Prediction System Using Functional-Link and Genetic Algorithm Neural Network for Multivariate Cloud Metrics},
	year = {2018},
	url={https://doi.org/10.1109/SOCA.2018.00014},
	doi={10.1109/SOCA.2018.00014}
}

```

# Installation

* Install the [current PyPI release](https://pypi.org/project/reflame/):
```sh 
$ python -m pip install reflame
```

* Install directly from source code
```sh 
$ git clone https://github.com/thieu1995/reflame.git
$ cd reflame
$ python -m pip install .
```

* In case, you want to install the development version from Github:
```sh 
$ python -m pip install git+https://github.com/thieu1995/reflame.git@dev/1.1.0
```

After installation, you can import Reflame as any other Python module:

```sh
$ python
>>> import reflame
>>> reflame.__version__
```

### Examples

Each example runs independently with data included in scikit-learn or generated
locally. Set `random_state` for the split and `seed` for training. The default
`score(X, y)` is R² for regression and accuracy for classification.

#### Predict a continuous target with a shallow FLNN

Fit the input and target scalers on the training rows. The target transformer
converts predictions back to the original units before computing RMSE.

```python
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from reflame import FlnnRegressor, MhaFlnnRegressor

X, y = load_diabetes(return_X_y=True, scaled=False)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
models = [
    FlnnRegressor(n_funcs=2, optimizer="Adam", max_epochs=50, seed=42),
    MhaFlnnRegressor(n_funcs=2, obj_name="RMSE", optimizer="OriginalGWO",
                     optimizer_paras={"epoch": 30, "pop_size": 20}, seed=42),
]
for model in models:
    pipeline = make_pipeline(MinMaxScaler((-1, 1)), model)
    reg = TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())
    reg.fit(X_train, y_train)
    rmse = np.sqrt(np.mean((reg.predict(X_test) - y_test) ** 2))
    print(type(model).__name__, "Test RMSE", round(rmse, 2))
```

#### Classify flowers and inspect probabilities

Reflame accepts string labels. Each column of `predict_proba` corresponds to
one entry in `classes_`. Use `scores` to calculate accuracy, weighted F1 and
cross-entropy in one call.

```python
from sklearn.datasets import load_iris
from reflame import Data, FlnnClassifier, MhaFlnnClassifier

iris = load_iris()
labels = iris.target_names[iris.target]
data = Data(iris.data, labels)
data.split_train_test(test_size=0.2, stratify=labels, random_state=42)
X_train, scaler = data.scale(data.X_train, scaling_methods="minmax")
X_test = scaler.transform(data.X_test)

for model in (
    FlnnClassifier(obj_name="CEL", max_epochs=60, seed=42),
    MhaFlnnClassifier(obj_name="CEL", optimizer="BaseGA",
                      optimizer_paras={"epoch": 20, "pop_size": 20}, seed=42),
):
    model.fit(X_train, data.y_train.ravel())
    probabilities = model.predict_proba(X_test[:1])[0]
    print(type(model).__name__, dict(zip(model.classes_, probabilities.round(3))))
    print(model.scores(X_test, data.y_test.ravel(), ["AS", "F1S", "CEL"]))
```

### New in 1.1.0

#### Fit a Ridge FLNN and tune its penalty

Ridge fits the output layer by regularized least squares without a random
initialization. For classification, place the scaler inside the pipeline so
each validation fold uses only its training rows to estimate the scale.

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from reflame import DataTransformer, RidgeFlnnClassifier, RidgeFlnnRegressor

x = np.linspace(-1, 1, 100).reshape(-1, 1)
reg = RidgeFlnnRegressor(n_funcs=2, alpha=0.01).fit(x, x[:, 0] ** 2)
print("Predictions", reg.predict([[0.25], [0.75]]))

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
pipe = Pipeline([("scale", DataTransformer("minmax")), ("model", RidgeFlnnClassifier())])
grid = {"model__alpha": [0.01, 0.1, 1.0], "model__n_funcs": [1, 2, 3]}
search = GridSearchCV(pipe, grid, cv=3, scoring="accuracy", error_score="raise")
search.fit(X_train, y_train)
print(search.best_params_, "Test accuracy", search.score(X_test, y_test))
```

#### Train a deep FLNN with early stopping

Each hidden layer learns a projection followed by a Chebyshev expansion.
Here the network reserves 20% of its training rows for validation and restores
the best epoch. The test rows stay outside training and validation.

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from reflame import DeepFlnnClassifier, DeepFlnnRegressor

X = np.random.default_rng(42).uniform(-1, 1, size=(400, 2))
y = X[:, 0] * X[:, 1]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
reg = DeepFlnnRegressor(hidden_sizes=(12, 6), n_funcs=2, max_epochs=80,
                        validation_fraction=0.2, patience=8, seed=42)
reg.fit(X_train, y_train)
print("Best epoch", reg.best_epoch_, "Test R²", reg.score(X_test, y_test))

X, y = make_moons(n_samples=400, noise=0.15, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
clf = DeepFlnnClassifier(hidden_sizes=(12,), n_funcs=2, max_epochs=60,
                         validation_fraction=0.2, patience=8, seed=42)
clf.fit(X_train, y_train)
print("Best epoch", clf.best_epoch_, "Test accuracy", clf.score(X_test, y_test))
```

#### Optimize a fixed deep network with Mealpy

With `hidden_sizes=(4, 2)`, Mealpy searches the weights and biases of both
hidden layers and the output layer. The example uses two threads. Set
`mode="single"` for sequential evaluation.

```python
import numpy as np
from sklearn.model_selection import train_test_split
from reflame import MhaDeepFlnnRegressor

X = np.linspace(-1, 1, 240).reshape(-1, 1)
y = np.sin(4 * X[:, 0])
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
model = MhaDeepFlnnRegressor(
    hidden_sizes=(4, 2), n_funcs=2, obj_name="RMSE", optimizer="OriginalGWO",
    optimizer_paras={"epoch": 50, "pop_size": 24}, mode="thread", n_workers=2, seed=42,
)
model.fit(X_train, y_train)
print("Parameters", model.n_parameters_, "Test RMSE", model.score(X_test, y_test, method="RMSE"))
```

#### Search depth, width and expansion order together

Both deep Mealpy estimators accept inclusive ranges. Each hidden layer can
choose a different width. The optional penalty charges a cost per active
weight or bias during training. Test accuracy excludes this penalty.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from reflame import DataTransformer, MhaDeepFlnnClassifier

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
model = MhaDeepFlnnClassifier(
    hidden_layers_range=(1, 3),
    neurons_range=(2, 8),
    n_funcs_range=(1, 4),
    complexity_penalty=0.0001,
    optimizer_paras={"epoch": 30, "pop_size": 20},
    seed=42,
)
pipe = make_pipeline(DataTransformer("minmax"), model).fit(X_train, y_train)
print("Depth", model.n_hidden_layers_, "Widths", model.hidden_sizes_)
print("Expansion order", model.n_funcs_, "Parameters", model.n_parameters_)
print("Test accuracy", pipe.score(X_test, y_test))
```

For the available [PerMetrics](https://github.com/thieu1995/permetrics) objectives,
inspect `MhaFlnnRegressor.SUPPORTED_REG_OBJECTIVES` and
`MhaFlnnClassifier.SUPPORTED_CLS_OBJECTIVES`. For more examples, see
[training and validation](https://github.com/thieu1995/reflame/blob/v1.1.0/docs/source/pages/quick_start.rst)
and [deep FLNN optimization](https://github.com/thieu1995/reflame/blob/v1.1.0/docs/source/pages/mha_deep.rst).

# Support (questions, problems)

### Official Links 

* Official source code repo: https://github.com/thieu1995/reflame
* Official document: https://reflame.readthedocs.io/
* Download releases: https://pypi.org/project/reflame/
* Issue tracker: https://github.com/thieu1995/reflame/issues
* Notable changes log: https://github.com/thieu1995/reflame/blob/master/ChangeLog.md
* Official chat group: https://t.me/+fRVCJGuGJg1mNDg1

* This project also related to our another projects which are "optimization" and "machine learning", check it here:
    * https://github.com/thieu1995/mealpy
    * https://github.com/thieu1995/metaheuristics
    * https://github.com/thieu1995/opfunu
    * https://github.com/thieu1995/enoppy
    * https://github.com/thieu1995/permetrics
    * https://github.com/thieu1995/MetaCluster
    * https://github.com/thieu1995/pfevaluator
    * https://github.com/thieu1995/intelelm
    * https://github.com/aiir-team
