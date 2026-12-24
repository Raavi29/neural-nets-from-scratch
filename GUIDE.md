# Deep Learning — study guide

> **Read this first.** The Deep Learning briefs say in bold that submitting
> AI-generated or copied code is **prohibited** and gets rejected. Nothing here
> was submitted for you. Use these files to *understand* the maths and shape of
> each model, then **write your own** version for any submission. The two
> from-scratch files below are the best way to actually learn what a framework
> hides.

## What's built and tested (pure NumPy, no TensorFlow)

| File | Assignment | What it shows | Result |
|------|-----------|---------------|--------|
| `ann_from_scratch.py` | 1 — ANN fundamentals | MLP with hand-written forward prop, backprop, softmax + cross-entropy, mini-batch SGD, on Iris | test acc ≈ 0.91 (lr 0.1), ≈ 0.96 (lr 0.5) |
| `autoencoder_from_scratch.py` | 5 — Autoencoders (core) | Dense autoencoder, 64→16 compression, hand-written backprop through 4 layers | recon MSE 0.18→0.018; 16-dim codes classify digits at 0.92 |

```
pip install -r deep-learning/requirements.txt
python deep-learning/ann_from_scratch.py
python deep-learning/autoencoder_from_scratch.py
pytest deep-learning/tests      # 3 tests, all pass
```

## The one thing to understand: backpropagation
`ann_from_scratch.py` is worth reading line by line. The key move is in
`backward()`:
1. For a softmax output with cross-entropy loss, the output error is simply
   `prediction − truth`.
2. For each earlier layer, the error flowing back is `(next error) @ Wᵀ`,
   multiplied by the activation's derivative (`sigmoid_deriv` here). That's the
   chain rule, one layer at a time.
3. Each weight's gradient is `(layer input)ᵀ @ (its error)`.

Once that clicks, every framework (`loss.backward()` in PyTorch, autograd in
Keras) is just doing these three steps for you, automatically.

## The experiments the brief asks for (assignment 1, Part 4)
- **Learning rate:** 0.01 is too slow for sigmoid here (~0.87). 0.1 clears the
  >0.90 target; 0.5 reaches ~0.96. Too high and it would diverge — try it.
- **Activation:** swap `sigmoid` for `tanh` or ReLU in the hidden layers; ReLU
  usually trains faster but needs careful init.
- **Depth:** more layers can overfit a tiny dataset like Iris (150 rows).
- Compare against `sklearn`'s `MLPClassifier` (the script prints it ≈ 0.93).

## Assignments that need TensorFlow/Keras (guides, not run here)
TensorFlow/PyTorch are large and aren't installed in this environment, so these
are described with runnable Keras sketches to adapt. Install first:
`pip install tensorflow`.

**Assignment 2 — CNN (image classification).**
```python
from tensorflow import keras
model = keras.Sequential([
    keras.layers.Conv2D(32, 3, activation="relu", input_shape=(28, 28, 1)),
    keras.layers.MaxPooling2D(),
    keras.layers.Conv2D(64, 3, activation="relu"),
    keras.layers.MaxPooling2D(),
    keras.layers.Flatten(),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(10, activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, epochs=5, validation_split=0.1)
```
The idea: convolution filters learn local patterns (edges, then shapes);
pooling shrinks the image while keeping the strongest signals.

**Assignment 3 — RNN for text generation.** Train a character-level LSTM:
`Embedding → LSTM(256) → Dense(vocab, softmax)`, feed it sequences of N
characters and predict the next one, then sample repeatedly to generate text.

**Assignment 4 — Self-Organizing Map (SOM).** A SOM has no backprop: you place
a grid of neurons in input space, and for each sample you move the closest
neuron (and its neighbours) toward it. After many passes, nearby neurons
represent similar inputs — an unsupervised 2-D map of the data. This one you
*could* also write in pure NumPy as an extension exercise (competitive learning,
a shrinking neighbourhood radius and learning rate).

**Assignment 5 (full) — Convolutional / denoising / variational autoencoders.**
The dense autoencoder here is the core; the convolutional version swaps Dense
for Conv2D/Conv2DTranspose, the denoising version trains noisy→clean, and the
VAE adds a sampled latent layer with a KL term. The from-scratch file teaches
the reconstruction-loss backprop that all of them share.

**Assignment 6 — Capstone.** Pick one track (NLP sentiment / image
classification / autoencoder+classifier), build 3 architectures, compare, and
write it up. The `autoencoder_from_scratch.py` result — that learned codes
classify digits at 0.92 — is exactly the Track C argument (features help
classification), so that file is a good starting point for Track C.
