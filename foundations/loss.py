import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        N = max(y_true.shape) # THIS FAILS ON two instances...
        N_p = max(y_pred.shape)
        if N != N_p:
            raise ValueError(f'True label and predicted label shape mismatch: true: {y_true.shape}, pred: {y_pred.shape}')
        y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
        return np.round(np.sum(-(1/N)*(y_true*np.log(y_pred)+(1-y_true)*np.log(1-y_pred))), decimals=4)

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        N = len(y_true)
        N_p = len(y_pred)
        if N != N_p:
            raise ValueError(f'True label and predicted label shape mismatch: true: {y_true.shape}, pred: {y_pred.shape}')
        y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
        return np.round(np.sum(np.sum(-(1/N)*y_true*np.log(y_pred), axis=1), axis=0), decimals=4)
