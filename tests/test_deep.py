import numpy as np
import pytest
import torch

from reflame import DeepFlnnRegressor
from reflame.model.deep_flnn import _Chebyshev
from reflame.utils.expand_util import expand_chebyshev


def test_chebyshev_autograd():
    x = torch.linspace(-1, 1, 6, dtype=torch.float64).reshape(3, 2).requires_grad_()
    block = _Chebyshev(5)
    np.testing.assert_allclose(block(x).detach(), expand_chebyshev(x.detach().numpy()), atol=1e-12)
    assert torch.autograd.gradcheck(block, x)


def test_trainable_hidden_layers():
    X = np.random.default_rng(42).uniform(-1, 1, (128, 2))
    y = X[:, 0] * X[:, 1]
    model = DeepFlnnRegressor(
        hidden_sizes=(10, 6), n_funcs=2, seed=3, max_epochs=60, optimizer_paras={"lr": 0.01}
    ).fit(X, y)
    assert model.score(X, y) > 0.9
    for layer in model.network_[::2]:
        assert layer.w.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        model.set_params(hidden_sizes=()).fit(X, y)
