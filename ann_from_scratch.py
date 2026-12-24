"""
ANN from scratch with NumPy  (Deep Learning assignment 1)
=========================================================

A multi-layer perceptron built with ONLY NumPy (no TensorFlow/PyTorch), trained
to classify the Iris dataset. It implements, by hand, the pieces a deep-learning
framework normally hides:

  forward propagation  ->  cross-entropy loss  ->  backpropagation (chain rule)
  ->  gradient-descent update.

Architecture (as the brief asks): 4 -> 8 (sigmoid) -> 6 (sigmoid) -> 3 (softmax).

NOTE ON SUBMISSION: the course forbids submitting AI-written code. Use this to
UNDERSTAND the maths, then write your own version for any submission. Nothing was
submitted on your behalf.

Run:  python deep-learning/ann_from_scratch.py
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# --------------------------- activations ---------------------------------- #
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_deriv(a):          # a is sigmoid(z) already
    return a * (1.0 - a)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)      # stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# --------------------------- the network ---------------------------------- #
class MLP:
    def __init__(self, layer_sizes=(4, 8, 6, 3), lr=0.01, seed=42):
        self.sizes = layer_sizes
        self.lr = lr
        rng = np.random.default_rng(seed)
        # He-ish scaling keeps early signals from exploding/vanishing.
        self.W = [rng.normal(0, np.sqrt(1.0 / a), (a, b))
                  for a, b in zip(layer_sizes[:-1], layer_sizes[1:])]
        self.b = [np.zeros((1, b)) for b in layer_sizes[1:]]

    def forward(self, X):
        """Return the list of activations, one per layer (input first)."""
        acts = [X]
        a = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            a = softmax(z) if i == len(self.W) - 1 else sigmoid(z)
            acts.append(a)
        return acts

    def backward(self, acts, y_onehot):
        """Backpropagation. Returns gradients for every W and b."""
        m = y_onehot.shape[0]
        dW = [None] * len(self.W)
        db = [None] * len(self.b)
        # Softmax + cross-entropy gives this clean output-layer delta:
        delta = (acts[-1] - y_onehot) / m
        for i in reversed(range(len(self.W))):
            dW[i] = acts[i].T @ delta
            db[i] = delta.sum(axis=0, keepdims=True)
            if i > 0:                                  # propagate into sigmoid layer
                delta = (delta @ self.W[i].T) * sigmoid_deriv(acts[i])
        return dW, db

    def step(self, dW, db):
        for i in range(len(self.W)):
            self.W[i] -= self.lr * dW[i]
            self.b[i] -= self.lr * db[i]

    def predict(self, X):
        return self.forward(X)[-1].argmax(axis=1)


def cross_entropy(probs, y_onehot):
    return float(-np.mean(np.sum(y_onehot * np.log(probs + 1e-9), axis=1)))


def one_hot(y, n_classes):
    out = np.zeros((y.size, n_classes))
    out[np.arange(y.size), y] = 1
    return out


def train(epochs=1500, batch_size=16, lr=0.1, seed=42):
    # The brief's starting point is lr=0.01, but sigmoid layers learn slowly
    # there (~0.87 test acc). A higher lr=0.1 clears the >0.90 target; lr=0.5
    # reaches ~0.96. Comparing these is exactly the experiment Part 4 asks for.
    X, y = load_iris(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp)

    net = MLP((4, 8, 6, 3), lr=lr, seed=seed)
    Y_tr = one_hot(y_tr, 3)
    rng = np.random.default_rng(seed)
    history = []

    for epoch in range(epochs):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), batch_size):
            idx = order[s:s + batch_size]
            acts = net.forward(X_tr[idx])
            dW, db = net.backward(acts, Y_tr[idx])
            net.step(dW, db)
        if epoch % 50 == 0:
            loss = cross_entropy(net.forward(X_tr)[-1], Y_tr)
            val_acc = (net.predict(X_val) == y_val).mean()
            history.append((epoch, loss, val_acc))

    test_acc = float((net.predict(X_te) == y_te).mean())
    return net, test_acc, history


def main() -> None:
    net, test_acc, history = train()
    print("epoch |  loss  | val_acc")
    for epoch, loss, val_acc in history:
        print(f"{epoch:5d} | {loss:.4f} |  {val_acc:.3f}")
    print(f"\nFinal test accuracy: {test_acc:.3f}  (target > 0.90)")

    # Compare with sklearn's MLP, as the brief asks.
    from sklearn.datasets import load_iris as _li
    from sklearn.model_selection import train_test_split as _tts
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler as _ss
    X, y = _li(return_X_y=True)
    X = _ss().fit_transform(X)
    Xtr, Xte, ytr, yte = _tts(X, y, test_size=0.3, random_state=42, stratify=y)
    sk = MLPClassifier(hidden_layer_sizes=(8, 6), max_iter=2000, random_state=42).fit(Xtr, ytr)
    print(f"sklearn MLPClassifier test accuracy: {sk.score(Xte, yte):.3f}")


if __name__ == "__main__":
    main()
