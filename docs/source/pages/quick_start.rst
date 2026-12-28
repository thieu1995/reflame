Training and validation
=======================

Install the published package with ``python -m pip install reflame``. For this
development branch, run ``python -m pip install -e ".[dev]"`` in the checkout.
Python 3.8 or newer is required. The package uses Mealpy 3.1.0 or newer and
PerMetrics 2.2.0 or newer.

Choose a model
--------------

Each family provides a regressor and a classifier. Use the same input conventions
and scikit-learn tools for all five families.

.. list-table::
   :header-rows: 1
   :widths: 23 43 34

   * - Family
     - What is fitted
     - Main controls
   * - Flnn
     - One affine output layer using PyTorch mini-batches
     - ``max_epochs``, ``batch_size``, ``optimizer``
   * - MhaFlnn
     - Output weights and biases by a Mealpy population search
     - ``obj_name``, ``optimizer_paras``, ``mode``
   * - RidgeFlnn
     - Regularized least squares solved by SVD
     - ``alpha``, ``fit_intercept``
   * - DeepFlnn
     - Hidden projections and output layer trained jointly by backpropagation
     - ``hidden_sizes`` and PyTorch controls
   * - MhaDeepFlnn
     - All projections and biases, optionally choosing the architecture in the same Mealpy run
     - ``hidden_layers_range``, ``neurons_range``, ``n_funcs_range``

See :doc:`mha_deep` for the two deep Mealpy estimators.

A classical functional link neural network (FLNN or FLANN) expands the inputs
using fixed functions, then learns one output layer. The expansion order controls
feature count. Increasing it keeps the network shallow. A typical random vector
functional link network (RVFL) instead freezes random hidden projections and
concatenates their outputs with the original inputs. Reflame uses deterministic
basis functions. Even in the deep extension, all projection weights are learned.

For background, see the descriptions of
`classical FLANNs <https://www.sciencedirect.com/science/article/pii/S0925231220302861>`_
and `RVFL architectures <https://www.sciencedirect.com/science/article/pii/S0020025515006799>`_.

Transform inputs
----------------

Use finite numeric arrays or pandas frames shaped ``(samples, features)``.
Keep the same columns and order at prediction time. Use an imputer or encoder
inside the pipeline for missing or categorical features. Classifiers take a
one-dimensional target of numeric or string labels. Regressors preserve
single-output and multi-output shapes.

The fitted model's ``transform_X(X)`` returns the input expansion in degree-major
order. For ``p`` input columns and ``n_funcs=k``, it produces ``p * k`` columns.
When Mealpy searches ``n_funcs_range``, use the fitted ``n_funcs_`` for ``k``.
Choose 1 through 10 terms from ``chebyshev``, ``legendre``, ``gegenbauer``,
``laguerre``, ``hermite``, ``power`` or ``trigonometric``. The last two retain
the cumulative sums used in 1.0. Scale before expanding, especially at high
orders. For Chebyshev features, try ``MinMaxScaler((-1, 1))``.

Split and tune
--------------

Reserve the test set first. The scaler below learns only from the training rows
in each fold. GridSearchCV refits the chosen configuration on the full training
partition. Report the test score after model selection.

.. literalinclude:: ../../../examples/exam_ridge_flnn.py
   :language: python

For regression, fit target transformations inside the search too. Predictions
are converted back to the original units. The default score is R² for regression
and accuracy for classification. Use a negative error scorer to minimize RMSE.

.. literalinclude:: ../../../examples/exam_standard_flnn_regression_gridsearch.py
   :language: python

Validation and early stopping
-----------------------------

A deep layer projects its input through a trainable affine map and tanh, then
expands each hidden coordinate using Chebyshev terms up to ``n_funcs``.
The first input expansion uses ``expand_name``. The following example selects
width and depth using a separate validation partition.

.. literalinclude:: ../../../examples/exam_deep_flnn.py
   :language: python

For PyTorch models, set ``validation_fraction=0.2, patience=10`` to hold out
20 percent of the rows received by fit. Classification splits are stratified.
The best validation weights are restored even when patience is unset.
Inspect ``loss_train_``, ``loss_validation_``, ``best_epoch_`` and ``n_iter_``.
A pipeline fits preceding transformers before this internal split. Use the
explicit split above for fully isolated validation. For ordered data use
chronological partitions or TimeSeriesSplit and keep internal validation off.

Seeds and parallelism
---------------------

Use an integer ``seed`` for PyTorch and Mealpy models. It controls initialization,
shuffling and the internal validation split, or is passed to Mealpy's solve.
Set ``random_state`` separately on external splitters. Ridge has no random step.
Use the same software versions, hardware, optimizer and mode for repeat runs.
Different Mealpy modes can update populations in different orders.

.. literalinclude:: ../../../examples/exam_mha_parallel.py
   :language: python

* ``single`` is the default sequential mode. ``swarm`` evaluates a population sequentially.
* ``thread`` and ``process`` distribute objective evaluations for compatible algorithms.
  Use at least two workers. Mealpy limits process workers to CPU count minus one.
  Keep a main guard for process execution and avoid nested worker pools.
* Alternatively, set ``n_jobs`` on GridSearchCV or cross_val_score and use
  ``mode="single"`` for each fit.
* Pass scalar bounds or one bound per parameter to ``fit(X, y, lb=-1, ub=1)``.
  Set bounds on the constructor to tune them in GridSearchCV.
  For shallow MhaFlnn models the parameter count is ``(p * n_funcs + 1) * n_outputs``. Classifiers have one
  output per class. For multiple regression targets, ``obj_weights`` specifies
  relative weights for the mean objective. Inspect ``optimizer_`` for the fitted
  optimizer and ``loss_train_`` for best fitness per epoch.

Metrics and persistence
-----------------------

Use ``model.scores(X, y, ["AS", "F1S", "CEL", "BSL"])`` for classification.
The probability columns follow ``classes_``. For precomputed predictions use
``model.evaluate(y, model.predict_proba(X), ["CEL"])``. Binary classification
uses the second class as positive. Multiclass precision, recall and F-scores
use weighted averaging. Ridge classification applies softmax to fitted one-hot
scores. Its probabilities are uncalibrated.

Use ``model.score(X, y, method="RMSE")`` for positive regression errors.
PerMetrics names and directions are available in ``SUPPORTED_REG_OBJECTIVES``
and ``SUPPORTED_CLS_OBJECTIVES`` on the Mealpy classes. Check each metric's
domain. For example, adjusted R² and residual standard error require more
samples than expanded inputs plus one. Reflame uses the input expansion width
for these statistics, which is only a proxy for deep model complexity.

Use ``save_model`` and ``load_model`` for individual estimators in a compatible
environment. Save the complete pipeline with joblib if preprocessing is needed.
Only load trusted files.
