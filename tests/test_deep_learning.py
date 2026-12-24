import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ann_from_scratch           # noqa: E402
import autoencoder_from_scratch   # noqa: E402


def test_ann_reaches_target_accuracy():
    _, test_acc, history = ann_from_scratch.train(seed=42)
    assert test_acc > 0.90                 # the brief's target
    # loss should fall over training
    first_loss = history[0][1]
    last_loss = history[-1][1]
    assert last_loss < first_loss


def test_ann_softmax_rows_sum_to_one():
    import numpy as np
    z = np.random.default_rng(0).normal(size=(5, 3))
    probs = ann_from_scratch.softmax(z)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_autoencoder_reconstruction_improves_and_codes_are_useful():
    start_mse, end_mse, code_acc, _ = autoencoder_from_scratch.run(seed=42)
    assert end_mse < start_mse * 0.6       # clearly better reconstruction
    assert code_acc > 0.85                 # 16-dim codes still classify digits well
