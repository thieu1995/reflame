#!/usr/bin/env python
# Created by "Thieu" at 15:23, 10/08/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

__version__ = "1.1.0"

from reflame.utils.data_toolkit import Data, DataTransformer
from reflame.model.mha_flnn import MhaFlnnRegressor, MhaFlnnClassifier
from reflame.model.standard_flnn import FlnnRegressor, FlnnClassifier

from reflame.model.ridge_flnn import RidgeFlnnClassifier, RidgeFlnnRegressor

from reflame.model.deep_flnn import DeepFlnnClassifier, DeepFlnnRegressor

from reflame.model.mha_deep_flnn import MhaDeepFlnnClassifier, MhaDeepFlnnRegressor

__all__ = [
    "MhaDeepFlnnRegressor",
    "MhaDeepFlnnClassifier",
    "DeepFlnnRegressor",
    "DeepFlnnClassifier",
    "RidgeFlnnRegressor",
    "RidgeFlnnClassifier",
    "Data",
    "DataTransformer",
    "FlnnClassifier",
    "FlnnRegressor",
    "MhaFlnnClassifier",
    "MhaFlnnRegressor",
]
