Optimizing deep functional links with Mealpy
============================================

``MhaDeepFlnnRegressor`` and ``MhaDeepFlnnClassifier`` use the same hidden stages
as the gradient-trained Deep FLNN. Each stage applies an affine projection,
tanh and a Chebyshev expansion. Mealpy searches every projection and bias,
including the output layer. The NumPy forward pass requires no gradients.
The hidden weights are part of each candidate and change during optimization.

Fixed architecture
------------------

Set ``hidden_sizes=(4, 2)`` to train two hidden projections with four and two
outputs. The example uses bounded inputs and a target near unit scale so the
default weight interval of [-1, 1] is a reasonable starting point. For larger
targets, consider a TransformedTargetRegressor or wider output bounds.

.. literalinclude:: ../../../examples/exam_mha_deep_flnn_regression.py
   :language: python

Joint architecture and weight search
-------------------------------------

Set ``architecture_candidates=[(3,), (6,), (4, 2)]`` to give the optimizer
three possible networks. This parameter takes precedence over ``hidden_sizes``.
The optimizer chooses a candidate index and continuous parameters together
during one run. A finite population can miss a candidate. Use separate fixed
architectures in a parameter grid if each one needs an independent training budget.

The training objective optionally charges ``complexity_penalty`` per active
weight or bias. For MSE or cross-entropy, the optimizer minimizes the metric
plus this cost. For accuracy or R², it maximizes the metric minus this cost.
The default penalty is zero. For example, a penalty of 0.001 adds 0.056 to the
training cross-entropy of a network with 56 active parameters.
``loss_train_`` tracks the best penalized objective per epoch. The estimator's
``score``, ``scores`` and ``evaluate`` report unpenalized metrics.

The example below fits the scaler and runs Mealpy on each training fold.
Validation log loss selects the penalty. GridSearchCV then repeats the search
on the complete training set, so the final architecture can differ from those
in the folds. The held-out test data is used only for the final evaluation.

.. literalinclude:: ../../../examples/exam_mha_deep_flnn_classification.py
   :language: python

Inspecting a fitted model
-------------------------

* ``hidden_sizes_`` gives the selected widths. ``n_parameters_`` counts active
  scalar weights and biases. ``network_.get_weights()`` returns a list of
  dictionaries with copies of ``w`` and ``b`` in layer order, ending at the output.
* For an input with ``p`` columns, the first projection receives ``p * n_funcs``
  inputs. A projection of width ``h`` receives ``d`` inputs and uses ``(d + 1) * h``
  parameters. The next layer receives ``h * n_funcs`` inputs. Use one output
  per regression target or class.
* All population members have the same vector length. When there are multiple
  choices, the first variable is a Mealpy IntegerVar selecting the architecture.
  The continuous part has space for the largest parameter count. Layers consume
  weights in row-major order followed by biases. Shorter networks ignore the
  remaining values. Scalar ``lb`` and ``ub`` apply to all continuous entries.
  Array bounds must match the largest parameter count or have length one.
* Set an integer ``seed`` for reproducible runs in a fixed environment. Set the
  splitter's ``random_state`` separately. Use ``single`` or ``swarm`` for sequential
  evaluation and ``thread`` or ``process`` with compatible optimizers for parallel
  evaluation. Keep cross-validation sequential when parallelizing Mealpy.
  Larger projections increase the search dimension and the cost per evaluation.
