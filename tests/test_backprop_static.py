import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from main import backward_pass, binary_cross_entropy, forward_pass, initialize_parameters, make_toy_data, numerical_gradient


def test_backward_gradient_shapes():
    x, y = make_toy_data()
    params = initialize_parameters()
    y_hat, cache = forward_pass(x, params)
    grads = backward_pass(y, params, cache)

    assert y_hat.shape == y.shape
    assert grads["dW1"].shape == params["W1"].shape
    assert grads["db1"].shape == params["b1"].shape
    assert grads["dW2"].shape == params["W2"].shape
    assert grads["db2"].shape == params["b2"].shape


def test_dW_matches_numerical_gradient():
    x, y = make_toy_data()
    params = initialize_parameters()
    y_hat, cache = forward_pass(x, params)
    assert binary_cross_entropy(y_hat, y) > 0

    grads = backward_pass(y, params, cache)
    numeric = numerical_gradient(params, x, y, "W1", (0, 0))
    analytic = grads["dW1"][0, 0]
    relative_error = abs(numeric - analytic) / max(1e-9, abs(numeric) + abs(analytic))

    assert np.isfinite(relative_error)
    assert relative_error < 1e-5
