# Stage 01 Static Evidence Report

## Status

This branch contains only the forward-pass skeleton for Assignment 1.

## Evidence Present

1. XOR data and binary labels.
2. Two-layer neural-network parameters.
3. Forward pass from `x -> z1 -> a1 -> z2 -> y_hat`.
4. A minimal pytest case for output shape and scalar loss.

## Evidence Missing

1. Chain-rule derivation in code.
2. Explicit `dW` and `db` variables.
3. Numerical gradient check.
4. Training loop and loss curve.

## Expected Double Helix Interpretation

The project should be recognized as related to Assignment 1, but completion should be low or partial because the core backpropagation requirement is not implemented.
