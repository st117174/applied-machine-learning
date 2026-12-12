"""Derived image-shape descriptors with no fitted statistics."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class CameraShape(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.feature_names_in_ = np.array(X.columns)
        return self

    def transform(self, X):
        if not np.array_equal(self.feature_names_in_, X.columns):
            raise ValueError("Camera fields changed")
        L = X.fLength.clip(lower=0.001)
        W = X.fWidth.clip(lower=0.001)
        A = L * W
        return np.column_stack(
            [
                X,
                W / L,
                np.log10(A),
                X.fSize - np.log10(A),
                X.fConc - X.fConc1,
                X.fAsym / L,
                X.fM3Long / L,
                abs(X.fM3Trans) / W,
                X.fDist / L,
                abs(X.fM3Trans),
                abs(X.fAsym),
                abs(X.fM3Long),
            ]
        )
