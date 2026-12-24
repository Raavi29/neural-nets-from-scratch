"""
Autoencoder from scratch with NumPy  (Deep Learning assignment 5, core idea)
============================================================================

A vanilla (fully-connected) autoencoder trained with NumPy on the 8x8 digit
images from scikit-learn (a small stand-in for MNIST so it runs fast and
offline). It learns to squeeze 64 pixels down to a small bottleneck and
reconstruct them, which is unsupervised dimensionality reduction.

It also checks the payoff: a logistic-regression classifier trained on the
learned 16-number codes should classify digits well -- evidence the codes
captured the useful structure.

The MNIST/convolutional/denoising/VAE variants the brief lists need
TensorFlow/Keras; GUIDE.md sketches those. This file is the from-scratch core.

Run:  python deep-learning/autoencoder_from_scratch.py
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class Autoencoder:
    """64 -> hidden(ReLU-ish via sigmoid) -> bottleneck -> ... -> 64 (sigmoid)."""

    def __init__(self, n_in=64, n_hidden=32, n_code=16, lr=0.5, seed=42):
        rng = np.random.default_rng(seed)
        def w(a, b):
            return rng.normal(0, np.sqrt(1.0 / a), (a, b))
        self.W1, self.b1 = w(n_in, n_hidden), np.zeros((1, n_hidden))
        self.W2, self.b2 = w(n_hidden, n_code), np.zeros((1, n_code))
        self.W3, self.b3 = w(n_code, n_hidden), np.zeros((1, n_hidden))
        self.W4, self.b4 = w(n_hidden, n_in), np.zeros((1, n_in))
        self.lr = lr

    def encode(self, X):
        h = sigmoid(X @ self.W1 + self.b1)
        return sigmoid(h @ self.W2 + self.b2)

    def _forward(self, X):
        h1 = sigmoid(X @ self.W1 + self.b1)
        code = sigmoid(h1 @ self.W2 + self.b2)
        h2 = sigmoid(code @ self.W3 + self.b3)
        out = sigmoid(h2 @ self.W4 + self.b4)
        return h1, code, h2, out

    def train(self, X, epochs=400, batch=64, seed=42):
        rng = np.random.default_rng(seed)
        losses = []
        for epoch in range(epochs):
            order = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                xb = X[order[s:s + batch]]
                h1, code, h2, out = self._forward(xb)
                m = len(xb)
                # MSE loss gradient through 4 sigmoid layers (chain rule).
                d_out = (out - xb) * out * (1 - out) / m
                dW4 = h2.T @ d_out
                db4 = d_out.sum(0, keepdims=True)
                d_h2 = (d_out @ self.W4.T) * h2 * (1 - h2)
                dW3 = code.T @ d_h2
                db3 = d_h2.sum(0, keepdims=True)
                d_code = (d_h2 @ self.W3.T) * code * (1 - code)
                dW2 = h1.T @ d_code
                db2 = d_code.sum(0, keepdims=True)
                d_h1 = (d_code @ self.W2.T) * h1 * (1 - h1)
                dW1 = xb.T @ d_h1
                db1 = d_h1.sum(0, keepdims=True)
                for p, g in ((self.W4, dW4), (self.b4, db4), (self.W3, dW3),
                             (self.b3, db3), (self.W2, dW2), (self.b2, db2),
                             (self.W1, dW1), (self.b1, db1)):
                    p -= self.lr * g
            if epoch % 50 == 0:
                out = self._forward(X)[-1]
                losses.append((epoch, float(np.mean((out - X) ** 2))))
        return losses

    def reconstruction_mse(self, X):
        out = self._forward(X)[-1]
        return float(np.mean((out - X) ** 2))


def run(seed: int = 42):
    X, y = load_digits(return_X_y=True)
    X = X / 16.0                                  # pixels 0..16 -> 0..1
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)

    ae = Autoencoder(lr=0.5, seed=seed)
    start_mse = ae.reconstruction_mse(X_te)
    losses = ae.train(X_tr, epochs=400, seed=seed)
    end_mse = ae.reconstruction_mse(X_te)

    # Do the learned 16-dim codes carry the digit information?
    clf = LogisticRegression(max_iter=2000)
    clf.fit(ae.encode(X_tr), y_tr)
    code_acc = clf.score(ae.encode(X_te), y_te)
    return start_mse, end_mse, code_acc, losses


def main() -> None:
    start_mse, end_mse, code_acc, losses = run()
    print("epoch |  recon MSE (train)")
    for epoch, loss in losses:
        print(f"{epoch:5d} | {loss:.4f}")
    print(f"\nTest reconstruction MSE: {start_mse:.4f} (before) -> {end_mse:.4f} (after)")
    print(f"Digit accuracy using only the 16-dim codes: {code_acc:.3f}")
    print("So 64 pixels compressed to 16 numbers still let us classify digits -- "
          "the autoencoder kept the useful structure.")


if __name__ == "__main__":
    main()
