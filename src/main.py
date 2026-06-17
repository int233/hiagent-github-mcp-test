import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def binary_cross_entropy(y_hat, y_true):
    eps = 1e-9
    y_hat = np.clip(y_hat, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(y_hat) + (1.0 - y_true) * np.log(1.0 - y_hat)))


def make_toy_data():
    x = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=float,
    )
    y = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=float)
    return x, y


def initialize_parameters(seed=7):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(scale=0.4, size=(2, 3)),
        "b1": np.zeros((1, 3)),
        "W2": rng.normal(scale=0.4, size=(3, 1)),
        "b2": np.zeros((1, 1)),
    }


def forward_pass(x, params):
    z1 = x @ params["W1"] + params["b1"]
    a1 = np.tanh(z1)
    z2 = a1 @ params["W2"] + params["b2"]
    y_hat = sigmoid(z2)
    cache = {"x": x, "z1": z1, "a1": a1, "z2": z2, "y_hat": y_hat}
    return y_hat, cache


def backward_pass(y_true, params, cache):
    """Stage 01 intentionally leaves backpropagation unfinished."""
    raise NotImplementedError("TODO: implement chain-rule gradients dW1/db1/dW2/db2")


def main():
    x, y = make_toy_data()
    params = initialize_parameters()
    y_hat, _ = forward_pass(x, params)
    loss = binary_cross_entropy(y_hat, y)

    print("Assignment 1 stage 01 skeleton.")
    print(f"loss={loss:.6f}")
    print("TODO: implement backward_pass, dW/db gradients, and numerical gradient check.")


if __name__ == "__main__":
    main()
