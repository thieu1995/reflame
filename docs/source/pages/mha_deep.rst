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

Search a range of architectures
-------------------------------

Set inclusive integer bounds to search depth, individual widths and expansion
order together with all weights and biases. The regressor and classifier share
the same controls. The following example permits one to three hidden layers,
two to six neurons per layer and one to four expansion terms.

.. literalinclude:: ../../../examples/exam_mha_deep_flnn_ranges.py
   :language: python

* ``hidden_layers_range=(1, 3)`` lets Mealpy choose one, two or three projections.
  Omit it to keep the depth equal to the length of ``hidden_sizes``.
* ``neurons_range=(2, 6)`` allows each layer to pick its own width in the same
  interval. For separate limits, supply one pair per possible layer, for example
  ``neurons_range=[(4, 8), (2, 5), (1, 3)]`` with a maximum depth of three.
  A two-layer solution uses the first two pairs. If only depth varies, provide
  one width in ``hidden_sizes`` to repeat it, or one width per possible layer.
* ``n_funcs_range=(1, 4)`` overrides ``n_funcs`` during search. The selected order
  applies to the input basis and every hidden Chebyshev expansion. Bounds must
  lie within 1 through 10. Omit the range to keep ``n_funcs`` fixed.
* Equal endpoints fix a value. To search only the expansion order, set
  ``hidden_sizes=(4, 2), n_funcs_range=(2, 5)``. The fitted attributes are
  separate from the constructor parameters, so each fit starts a fresh search.

For a short list of specific topologies, ``architecture_candidates=[(3,), (6,), (4, 2)]``
still takes precedence over ``hidden_sizes``. It can be combined with
``n_funcs_range``. Omit ``hidden_layers_range`` and ``neurons_range`` when using this list.

Mealpy samples the search space without building a list of every combination.
Larger ranges may need more epochs or a larger population. A finite search
can miss architectures, so compare validation results across seeds before
drawing conclusions about a particular topology.

Controlling complexity and validating the search
-------------------------------------------------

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

* ``n_hidden_layers_`` gives the selected depth and ``hidden_sizes_`` gives the
  active widths. ``n_funcs_`` is the fitted expansion order. ``n_parameters_`` counts active
  scalar weights and biases. ``network_.get_weights()`` returns a list of
  dictionaries with copies of ``w`` and ``b`` in layer order, ending at the output.
* For an input with ``p`` columns, the first projection receives ``p * n_funcs_``
  inputs. Training computes the largest requested input expansion once and
  slices its degree blocks for each solution. After fitting, ``transform_X``
  produces only the selected blocks. A projection of width ``h`` receives ``d`` inputs and uses ``(d + 1) * h``
  parameters. The next layer receives ``h * n_funcs_`` inputs. Use one output
  per regression target or class.
* All population members have the same vector length. Range search uses
  Mealpy integer variables for depth and each possible width. The explicit
  candidate list uses an index instead. A variable expansion order adds one
  integer. Inactive widths are ignored. The continuous part reserves space
  for the largest parameter count across all allowed depths. Layers consume
  weights in row-major order followed by biases. Shorter networks ignore the
  remaining values. Scalar ``lb`` and ``ub`` apply to all continuous entries.
  Array bounds must match the largest parameter count or have length one.
* Set an integer ``seed`` for reproducible runs in a fixed environment. Set the
  splitter's ``random_state`` separately. Use ``single`` or ``swarm`` for sequential
  evaluation and ``thread`` or ``process`` with compatible optimizers for parallel
  evaluation. Keep cross-validation sequential when parallelizing Mealpy.
  Larger projections increase the search dimension and the cost per evaluation.
