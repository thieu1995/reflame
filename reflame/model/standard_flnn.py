"""Shallow functional link networks trained by gradient descent."""

from torch import nn

from reflame.base_flnn import ClassificationMixin, RegressionMixin
from reflame.base_flnn_torch import BaseTorchFlnn


class FlnnRegressor(RegressionMixin, BaseTorchFlnn):
    """Fit one affine output layer on expanded features using MSE, MAE or Huber loss."""

    SUPPORTED_LOSSES = {"MSE": nn.MSELoss, "MAE": nn.L1Loss, "Huber": nn.HuberLoss}

    def __init__(
        self,
        expand_name="chebyshev",
        n_funcs=4,
        act_name="none",
        obj_name="MSE",
        max_epochs=1000,
        batch_size=32,
        optimizer="SGD",
        optimizer_paras=None,
        verbose=False,
        seed=None,
        validation_fraction=0.0,
        patience=None,
        shuffle=True,
    ):
        self.expand_name = expand_name
        self.n_funcs = n_funcs
        self.act_name = act_name
        self.obj_name = obj_name
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.optimizer = optimizer
        self.optimizer_paras = optimizer_paras
        self.verbose = verbose
        self.seed = seed
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.shuffle = shuffle


class FlnnClassifier(ClassificationMixin, BaseTorchFlnn):
    """Learn class logits with cross entropy or binary cross entropy."""

    SUPPORTED_LOSSES = {
        "NLLL": nn.NLLLoss,
        "CEL": nn.CrossEntropyLoss,
        "BCEL": nn.BCELoss,
        "BCELL": nn.BCEWithLogitsLoss,
    }

    def __init__(
        self,
        expand_name="chebyshev",
        n_funcs=4,
        act_name="none",
        obj_name="NLLL",
        max_epochs=1000,
        batch_size=32,
        optimizer="SGD",
        optimizer_paras=None,
        verbose=False,
        seed=None,
        validation_fraction=0.0,
        patience=None,
        shuffle=True,
    ):
        self.expand_name = expand_name
        self.n_funcs = n_funcs
        self.act_name = act_name
        self.obj_name = obj_name
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.optimizer = optimizer
        self.optimizer_paras = optimizer_paras
        self.verbose = verbose
        self.seed = seed
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.shuffle = shuffle
