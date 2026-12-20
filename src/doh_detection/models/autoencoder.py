"""A flow-level autoencoder implemented with scikit-learn's MLPRegressor."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from sklearn.neural_network import MLPRegressor


class AutoencoderDetector:
    """Dense reconstruction model with validation-based early stopping."""

    def __init__(
        self,
        *,
        embedding_dim: int = 8,
        max_epochs: int = 200,
        patience: int = 20,
        min_delta: float = 1e-5,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        alpha: float = 0.0001,
        random_state: int = 42,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.max_epochs = max_epochs
        self.patience = patience
        self.min_delta = min_delta
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.random_state = random_state
        self.model_: MLPRegressor | None = None
        self.best_validation_mse_: float | None = None
        self.epochs_trained_: int = 0

    def fit(self, train_x: np.ndarray, validation_x: np.ndarray) -> "AutoencoderDetector":
        if train_x.ndim != 2 or validation_x.ndim != 2:
            raise ValueError("Autoencoder inputs must be two-dimensional arrays")
        if train_x.shape[1] != validation_x.shape[1]:
            raise ValueError("Training and validation feature dimensions differ")
        if not len(train_x) or not len(validation_x):
            raise ValueError("Autoencoder needs non-empty training and validation data")
        if not np.isfinite(train_x).all() or not np.isfinite(validation_x).all():
            raise ValueError("Autoencoder data must be finite")
        if self.learning_rate <= 0 or self.alpha < 0 or self.max_epochs < 1 or self.patience < 1:
            raise ValueError("Invalid learning rate, regularization, epochs, or patience")
        self.training_history_ = []
        self.best_epoch_ = None
        n_features = train_x.shape[1]
        self.model_ = MLPRegressor(
            hidden_layer_sizes=(64, 16, self.embedding_dim, 16, 64),
            activation="relu",
            solver="adam",
            learning_rate_init=self.learning_rate,
            alpha=self.alpha,
            batch_size=min(self.batch_size, len(train_x)),
            max_iter=1,
            shuffle=True,
            random_state=self.random_state,
            early_stopping=False,
            tol=0,
        )
        best_loss = float("inf")
        best_weights = None
        stale_epochs = 0
        for epoch in range(self.max_epochs):
            self.model_.partial_fit(train_x, train_x)
            validation_loss = float(np.mean((self.model_.predict(validation_x) - validation_x) ** 2))
            train_loss = float(np.mean((self.model_.predict(train_x) - train_x) ** 2))
            if not np.isfinite(validation_loss) or not np.isfinite(train_loss):
                raise ValueError("Autoencoder diverged: nonfinite loss")
            self.training_history_.append({"epoch": epoch + 1, "train_mse": train_loss,
                                           "selection_validation_mse": validation_loss})
            self.epochs_trained_ = epoch + 1
            if validation_loss < best_loss - self.min_delta:
                best_loss = validation_loss
                self.best_epoch_ = epoch + 1
                best_weights = (deepcopy(self.model_.coefs_), deepcopy(self.model_.intercepts_))
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.patience:
                    break
        if best_weights is None:
            raise RuntimeError("Autoencoder did not produce a valid validation checkpoint")
        self.model_.coefs_, self.model_.intercepts_ = best_weights
        self.best_validation_mse_ = best_loss
        if self.model_.n_outputs_ != n_features:
            raise RuntimeError("Autoencoder output dimension does not match input")
        return self

    def reconstruct(self, values: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Autoencoder must be fitted before prediction")
        return self.model_.predict(values)

    def score_samples(self, values: np.ndarray) -> np.ndarray:
        """Return mean squared reconstruction error; larger means more anomalous."""
        return np.mean((self.reconstruct(values) - values) ** 2, axis=1)
