# Version 1.1.0 (2026-12-28)

## 🧠 Models and training

- Replace Skorch with a native CPU PyTorch loop for `FlnnRegressor` and `FlnnClassifier`. Compute the input expansion once per fit, shuffle with a local generator, and train in mini-batches.
- Add `RidgeFlnnRegressor` and `RidgeFlnnClassifier`. Both solve regularized least squares by SVD. The classifier learns one-hot targets and returns uncalibrated softmax probabilities.
- Add `DeepFlnnRegressor` and `DeepFlnnClassifier`. Each hidden stage learns a projection, bounds it with tanh and expands it through a differentiable Chebyshev recurrence. All projections are trainable. The original shallow models retain a single learned output layer.
- Add Huber regression loss. Train classifiers on logits, normalize over classes and preserve the original label space. Binary cross entropy uses the difference of two logits.
- Add optional stratified classification or random regression holdouts for PyTorch models through `validation_fraction`. Restore the best weights and optionally stop after `patience` epochs without improvement.
- Add `MhaDeepFlnnRegressor` and `MhaDeepFlnnClassifier` with NumPy evaluation of all hidden and output weights. Set `hidden_sizes` for a fixed network or `architecture_candidates` for a joint Mealpy search over depth, width, weights and biases.
- Search inclusive `hidden_layers_range`, `neurons_range` and `n_funcs_range` in both deep Mealpy estimators. Each hidden layer can have independent width bounds. Explicit candidate lists remain available.
- Expose `n_hidden_layers_` and `n_funcs_` alongside `hidden_sizes_`. Reuse the highest-order feature matrix during search and use the selected degree for predictions, scores and the active parameter penalty.
- Add an optional per-parameter `complexity_penalty` to deep Mealpy training. Inspect the selected widths and active parameter count with `hidden_sizes_` and `n_parameters_`. Validation and test scores exclude this penalty.
- Add runnable examples of fixed-network regression and cross-validated architecture search for classification. Cover mixed-variable decoding, serial and parallel repeatability, scikit-learn compatibility and multi-output weighting.

## 🔁 Reproducibility and optimization

- Require Mealpy 3.1.0 or newer. Preserve constructor parameters for cloning and build an independent optimizer for each fit. Inspect the result with `optimizer_`.
- Pass `seed` to Mealpy and use local initialization and shuffle streams in PyTorch. Ridge training is deterministic without a seed. External splitters take their own `random_state`.
- Expose `mode` and `n_workers`. Use a picklable objective with candidate-local weights for single, swarm, thread and process evaluation. Release the objective's training arrays after fitting.
- Accept scalar, singleton or full parameter vectors for `lb` and `ub`. Constructor bounds can be tuned by GridSearchCV. Explicit fit bounds override them for one run.
- Validate multi-output weights and optimize the weighted mean. Select the optimization direction from the task-specific PerMetrics registry. Shallow Mealpy classification defaults to accuracy. Deep Mealpy classification defaults to cross-entropy.

## 🧪 Data, scoring and migration

- Support Python 3.8 and newer, scikit-learn 1.3.2 and newer, and PerMetrics 2.2.0 and newer. Version 2.2.0 exposes 55 regression and 28 classification objective names including aliases. Route probabilistic metrics separately from label metrics.
- Use R² as the default regression score so model selection maximizes the correct quantity. Request positive RMSE with `method="RMSE"` or use `scoring="neg_root_mean_squared_error"` in model selection. Classifiers default to accuracy.
- Validate finite input matrices, feature names, label types and dimensions. Provide `classes_`, `predict_proba`, `n_features_in_` and `transform_X`. Preserve the target dimensions of regression predictions, including single-row and multi-output cases.
- Make DataTransformer cloneable and refit its scalers on each training fold. Correct Yeo–Johnson and Box–Cox transformations and inverses on individual columns.
- Replace handwritten polynomial coefficients with SciPy evaluations. This changes incorrect higher-order Legendre and Gegenbauer values. Preserve cumulative power and trigonometric blocks.
- Refit models saved by 1.0.x. Internal network classes and serialized states have changed. Skorch-specific keyword arguments and callbacks are no longer accepted. Pass native optimizer parameters such as `{"lr": 0.01}` via `optimizer_paras`. Use CEL or NLLL for multiclass training and BCEL or BCELL for binary training. Unsupported legacy loss names now raise an error.

## 📚 Examples, documentation and CI

- Demonstrate train-only preprocessing, validation, held-out testing, target scaling inside cross-validation, parallel Mealpy evaluation and model persistence. Replace missing CSV references and correct citation and badge targets.
- Exercise all estimators with scikit-learn checks, Pipeline, GridSearchCV, seeded refits, persistence and metric tests. Run examples in isolated temporary directories.
- Run all six README examples independently in the test suite. The examples cover all ten estimators, including joint architecture and weight search.
- Test Python 3.8 through 3.14, build Sphinx with warnings as errors and validate both distributions. For a version tag on the history of `master`, CI checks the package version, creates a GitHub release from this changelog and publishes the same artifacts to TestPyPI and PyPI.


# Version 1.0.1

+ Update default activation of FLNN-based to None. However, user can still set activation for FLNN-based model for classification problems.
+ Update tests and examples folders.
+ Update required libraries to the newest version (mealpy>=3.0.1, permetrics>=1.5.0)
+ Update docs folder and document page.
+ Update DOI

# Version 1.0.0

+ Add infors (CODE_OF_CONDUCT.md, MANIFEST.in, LICENSE, README.md, requirements.txt, CITATION.cff)
+ Add util modules (data_toolkit, validator, evaluator, expand_util, activation)
+ Add FlnnRegressor and FlnnClassifier classes (Based on Pytorch and Skorch)
+ Add MhaFlnnRegressor and MhaFlnnClassifier classes
+ Add publish workflows
+ Add examples, tests, and documents folders
