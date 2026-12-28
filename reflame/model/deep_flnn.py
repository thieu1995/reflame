"""Stack trainable projections with differentiable Chebyshev feature maps."""

from numbers import Integral

import torch
from torch import nn

from reflame.base_flnn_torch import FLNN
from reflame.model.standard_flnn import FlnnClassifier, FlnnRegressor


class _Chebyshev(nn.Module):
    def __init__(self, degree):
        super().__init__()
        self.degree = degree

    def forward(self, x):
        # T_0 = 1 is omitted because the next projection already has a bias.
        previous, current = torch.ones_like(x), x
        blocks = [current]
        for _ in range(1, self.degree):
            previous, current = current, 2 * x * current - previous
            blocks.append(current)
        return torch.cat(blocks, dim=1)


class _StackedLinks:
    def _create_network(self, inputs, rng):
        if not isinstance(self.hidden_sizes, (tuple, list)) or not self.hidden_sizes:
            raise ValueError("hidden_sizes must be a nonempty tuple or list of positive integers")
        layers = []
        for width in self.hidden_sizes:
            if not isinstance(width, Integral) or width <= 0:
                raise ValueError("Each hidden width must be a positive integer")
            # Tanh keeps inputs to each Chebyshev block within [-1, 1].
            layers.extend([FLNN(inputs, width, rng, "tanh"), _Chebyshev(self.n_funcs)])
            inputs = width * self.n_funcs
        layers.append(FLNN(inputs, self.n_outputs_, rng, self._activation_))
        return nn.Sequential(*layers)


class DeepFlnnRegressor(_StackedLinks, FlnnRegressor):
    """Regress with trainable hidden layers. Each hidden width precedes a Chebyshev expansion."""

    def __init__(
        self,
        hidden_sizes=(16,),
        expand_name="chebyshev",
        n_funcs=4,
        act_name="none",
        obj_name="MSE",
        max_epochs=100,
        batch_size=32,
        optimizer="Adam",
        optimizer_paras=None,
        verbose=False,
        seed=None,
        validation_fraction=0.0,
        patience=None,
        shuffle=True,
    ):
        super().__init__(
            expand_name,
            n_funcs,
            act_name,
            obj_name,
            max_epochs,
            batch_size,
            optimizer,
            optimizer_paras,
            verbose,
            seed,
            validation_fraction,
            patience,
            shuffle,
        )
        self.hidden_sizes = hidden_sizes


class DeepFlnnClassifier(_StackedLinks, FlnnClassifier):
    """Classify with jointly trained hidden projections and a logit output layer."""

    def __init__(
        self,
        hidden_sizes=(16,),
        expand_name="chebyshev",
        n_funcs=4,
        act_name="none",
        obj_name="CEL",
        max_epochs=100,
        batch_size=32,
        optimizer="Adam",
        optimizer_paras=None,
        verbose=False,
        seed=None,
        validation_fraction=0.0,
        patience=None,
        shuffle=True,
    ):
        super().__init__(
            expand_name,
            n_funcs,
            act_name,
            obj_name,
            max_epochs,
            batch_size,
            optimizer,
            optimizer_paras,
            verbose,
            seed,
            validation_fraction,
            patience,
            shuffle,
        )
        self.hidden_sizes = hidden_sizes
