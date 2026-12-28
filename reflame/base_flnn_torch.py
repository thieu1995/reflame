"""Native CPU PyTorch training on precomputed functional expansions."""

from copy import deepcopy
from numbers import Integral

import numpy as np
import torch
from sklearn.base import is_classifier
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

from reflame.base_flnn import BaseFlnn


class FLNN(nn.Module):
    """Trainable affine readout with local random initialization."""

    def __init__(self, inputs, outputs, rng, act_name):
        super().__init__()
        limit = inputs**-0.5
        self.w = nn.Parameter(torch.tensor(rng.uniform(-limit, limit, (inputs, outputs)), dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(outputs))
        self.act_name = act_name
        if act_name == "prelu":
            self.prelu = nn.PReLU()

    def forward(self, x):
        z = x @ self.w + self.b
        if self.act_name == "none":
            return z
        if self.act_name == "prelu":
            return self.prelu(z)
        if self.act_name in ("softmax", "softmin", "log_softmax"):
            return getattr(F, self.act_name)(z, dim=1)
        if self.act_name not in (
            "relu",
            "rrelu",
            "hardtanh",
            "relu6",
            "sigmoid",
            "hardsigmoid",
            "tanh",
            "silu",
            "mish",
            "hardswish",
            "elu",
            "celu",
            "selu",
            "gelu",
            "hardshrink",
            "leaky_relu",
            "logsigmoid",
            "softplus",
            "softshrink",
            "softsign",
            "tanhshrink",
        ):
            raise ValueError(f"Unknown activation {self.act_name}")
        return getattr(F, self.act_name)(z)

    def get_weights(self):
        return {key: value.detach().numpy().copy() for key, value in self.named_parameters()}


class BaseTorchFlnn(BaseFlnn):
    """Train mini-batches with a local generator. Optionally restore the best validation epoch."""

    SUPPORTED_OPTIMIZERS = (
        "Adadelta",
        "Adagrad",
        "Adam",
        "Adamax",
        "AdamW",
        "ASGD",
        "NAdam",
        "RAdam",
        "RMSprop",
        "Rprop",
        "SGD",
    )

    def _create_network(self, inputs, rng):
        return FLNN(inputs, self.n_outputs_, rng, self._activation_)

    def _loss(self, output, target):
        if self.obj_name in ("BCEL", "BCELL"):
            # Binary softmax is a sigmoid of the difference between the two logits.
            return F.binary_cross_entropy_with_logits(output[:, 1] - output[:, 0], target.float())
        if self.obj_name in ("NLLL", "CEL"):
            return F.cross_entropy(output, target)
        return self.SUPPORTED_LOSSES[self.obj_name]()(output, target)

    def _check_parameters(self):
        if self.obj_name not in self.SUPPORTED_LOSSES or self.optimizer not in self.SUPPORTED_OPTIMIZERS:
            raise ValueError("Check obj_name and optimizer against SUPPORTED_LOSSES and SUPPORTED_OPTIMIZERS")
        if self.obj_name in ("BCEL", "BCELL") and self.n_outputs_ != 2:
            raise ValueError("BCEL and BCELL require exactly two classes")
        for value in (self.max_epochs, self.batch_size):
            if not isinstance(value, Integral) or value < 1:
                raise ValueError("max_epochs and batch_size must be positive integers")
        if not 0 <= self.validation_fraction < 1:
            raise ValueError("validation_fraction must be in [0, 1)")
        if self.patience is not None and (
            not self.validation_fraction or not isinstance(self.patience, Integral) or self.patience < 1
        ):
            raise ValueError("patience requires a positive integer and validation_fraction > 0")

    def fit(self, X, y):
        """Train on X and y. A nonzero validation_fraction reserves a seeded holdout."""
        features, target = self._prepare(X, y)
        self._check_parameters()
        train, valid = np.arange(len(target)), None
        if self.validation_fraction:
            train, valid = train_test_split(
                train,
                test_size=self.validation_fraction,
                random_state=self.seed,
                stratify=target if is_classifier(self) else None,
            )
        rng = np.random.default_rng(self.seed)
        dtype = torch.float32 if is_classifier(self) else torch.float64
        x = torch.tensor(features, dtype=dtype)
        y = torch.tensor(target, dtype=torch.long if is_classifier(self) else dtype)
        self._activation_ = {"leakyrelu": "leaky_relu", "logsoftmax": "log_softmax"}.get(
            self.act_name, self.act_name
        )
        if is_classifier(self) and self._activation_ in ("softmax", "sigmoid", "log_softmax"):
            self._activation_ = "none"  # losses consume logits, normalization happens in predict_proba
        network = self._create_network(x.shape[1], rng).to(dtype=dtype)
        params = dict(self.optimizer_paras or {})
        if self.optimizer == "SGD":
            params.setdefault("lr", 0.01)
        optimizer = getattr(torch.optim, self.optimizer)(network.parameters(), **params)
        self.loss_train_, self.loss_validation_ = [], []
        best_loss, best_state = np.inf, None
        self.best_epoch_ = None
        for epoch in range(1, self.max_epochs + 1):
            network.train()
            total = 0.0
            indices = rng.permutation(train) if self.shuffle else train
            for start in range(0, len(train), self.batch_size):
                batch = indices[start : start + self.batch_size]
                optimizer.zero_grad()
                loss = self._loss(network(x[batch]), y[batch])
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss. Scale X and y or reduce the learning rate.")
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            self.loss_train_.append(total / len(train))
            if self.verbose:
                print(f"Epoch {epoch} loss {self.loss_train_[-1]:.6g}")
            network.eval()
            if valid is not None:
                with torch.no_grad():
                    value = self._loss(network(x[valid]), y[valid]).item()
                if not np.isfinite(value):
                    raise ValueError("Non-finite validation loss")
                self.loss_validation_.append(value)
                if value < best_loss:
                    best_loss, self.best_epoch_, best_state = value, epoch, deepcopy(network.state_dict())
                elif self.patience is not None and epoch - self.best_epoch_ >= self.patience:
                    break
        if best_state is not None:
            network.load_state_dict(best_state)
        self.n_iter_ = len(self.loss_train_)
        self.network_ = network
        return self

    def _output(self, features):
        with torch.no_grad():
            dtype = next(self.network_.parameters()).dtype
            out = self.network_(torch.tensor(features, dtype=dtype))
            if is_classifier(self):
                out = torch.softmax(out, dim=1)
            return out.numpy()
