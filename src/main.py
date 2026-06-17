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
    m = y_true.shape[0]
    dz2 = (cache["y_hat"] - y_true) / m
    dW2 = cache["a1"].T @ dz2
    db2 = np.sum(dz2, axis=0, keepdims=True)

    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (1.0 - np.tanh(cache["z1"]) ** 2)
    dW1 = cache["x"].T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)

    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}


def loss_for_parameter(params, x, y, parameter_name, index, value):
    trial_params = {name: array.copy() for name, array in params.items()}
    trial_params[parameter_name][index] = value
    y_hat, _ = forward_pass(x, trial_params)
    return binary_cross_entropy(y_hat, y)


def numerical_gradient(params, x, y, parameter_name="W1", index=(0, 0), epsilon=1e-5):
    value = params[parameter_name][index]
    loss_plus = loss_for_parameter(params, x, y, parameter_name, index, value + epsilon)
    loss_minus = loss_for_parameter(params, x, y, parameter_name, index, value - epsilon)
    return (loss_plus - loss_minus) / (2.0 * epsilon)


def main():
    x, y = make_toy_data()
    params = initialize_parameters()
    y_hat, cache = forward_pass(x, params)
    loss = binary_cross_entropy(y_hat, y)
    grads = backward_pass(y, params, cache)
    numeric = numerical_gradient(params, x, y, "W1", (0, 0))
    analytic = grads["dW1"][0, 0]
    relative_error = abs(numeric - analytic) / max(1e-9, abs(numeric) + abs(analytic))

    print("Backpropagation static evidence demo finished.")
    print(f"loss={loss:.6f}")
    print(f"dW1_shape={grads['dW1'].shape}, db1_shape={grads['db1'].shape}")
    print(f"dW2_shape={grads['dW2'].shape}, db2_shape={grads['db2'].shape}")
    print(f"numeric_gradient_W1_0_0={numeric:.8f}")
    print(f"analytic_gradient_W1_0_0={analytic:.8f}")
    print(f"relative_error={relative_error:.8e}")


if __name__ == "__main__":
    main()
