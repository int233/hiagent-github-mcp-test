import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from main import binary_cross_entropy, forward_pass, initialize_parameters, make_toy_data


def test_forward_pass_shape_and_loss_are_defined():
    x, y = make_toy_data()
    params = initialize_parameters()
    y_hat, cache = forward_pass(x, params)

    assert y_hat.shape == y.shape
    assert cache["a1"].shape == (4, 3)
    assert binary_cross_entropy(y_hat, y) > 0
