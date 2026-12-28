"""Fit the label mapping on training labels and reuse it for test labels."""

from reflame import Data

encoded, encoder = Data.encode_label(["red", "green", "blue", "red"])
print(encoded, encoder.transform(["green"]), encoder.inverse_transform(encoded))
