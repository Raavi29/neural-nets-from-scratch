# Neural networks from scratch

Two neural networks in plain NumPy, with the forward pass and backpropagation written by hand. No TensorFlow or PyTorch.

| File | What it is | Result |
|---|---|---|
| `ann_from_scratch.py` | A classifier for the Iris flowers: softmax, cross-entropy, mini-batch training | test accuracy about 0.96 at learning rate 0.5 |
| `autoencoder_from_scratch.py` | Squeezes 64-pixel digits into 16 numbers and rebuilds them | the 16 numbers alone still classify the digits at about 0.92 |

## Run it

```
pip install -r requirements.txt
python ann_from_scratch.py
python autoencoder_from_scratch.py
pytest tests        # 3 tests
```

Start with `backward()` in `ann_from_scratch.py`. It is the chain rule, one layer at a time, and it is what `loss.backward()` does for you in a framework. The [study notes](docs/GUIDE.md) go through it, and describe the CNN, RNN and other networks that are not built here.

## About this repo

This is a worked project based on a Tutedude course, and I am still studying it. It is coursework, not original research, and nothing here was submitted to the course.
