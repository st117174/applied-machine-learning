"""Within-row descriptors of the operating state."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class Signals(TransformerMixin, BaseEstimator):
    def __init__(self, mode=1):
        self.mode = mode

    def fit(self, X, y=None):
        self.typical_ = np.maximum(np.median(np.abs(X[:, 12:18]), axis=0), 0.001)
        return self

    def transform(self, X):
        if not self.mode:
            return X
        current, temp, speed = X[:, :6], X[:, 6:12], X[:, 12:18]

        def rms(z):
            return np.sqrt(np.mean(z**2, axis=1))

        v = [
            X,
            rms(current),
            rms(speed),
            np.abs(speed),
            np.abs(current),
            temp - temp.mean(1, keepdims=True),
        ]
        if self.mode == 2:
            v.extend(
                [
                    np.arcsinh(speed / self.typical_),
                    current * speed,
                    X[:, 18] * rms(speed),
                ]
            )
        return np.column_stack(v)
