# Assignment 1 Stage 02: Single-Point Gradient Check

This branch is a lightweight GitHub evidence sample for **神经网络建模与计算 / Assignment 1: Backpropagation from Scratch**.

It demonstrates a simple static-analysis-friendly project for the topic **Backpropagation from Scratch**. The code implements a two-layer neural network, explicit `dW` / `db` gradients, a backward pass based on the chain rule, and a numerical gradient check. The platform should treat this branch as static evidence only: it can inspect files, source code, tests, and reports, but it should not claim that the experiment has been fully executed or GPU-validated.

## Course Context

- Course: 神经网络建模与计算
- Chapter: 第2讲 神经网络与反向传播
- Project theme: Backpropagation from Scratch
- Related concepts: chain rule, forward pass, backward pass, `dW`, `db`, loss function, numerical gradient checking

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── src/
│   └── main.py
├── tests/
│   └── test_backprop_static.py
└── reports/
    └── static_evidence_report.md
```

## Quick Start

```bash
pip install -r requirements.txt
python src/main.py
pytest -q
```

Expected output includes a scalar loss, gradient tensor shapes, and a small numerical-gradient relative error.

## Static Evidence Checklist

- The README states the course, chapter, target concept, and branch purpose.
- The source file contains explicit `forward_pass`, `backward_pass`, `dW1`, `db1`, `dW2`, and `db2` variables.
- The script prints a numerical gradient check for at least one parameter.
- The test file checks shape consistency and validates one gradient by finite difference.
- The report explains why this branch is static evidence and what still requires runtime verification.

## Stage Boundary

This is stronger than a skeleton submission, but it is not yet the final revision. It has a single-point gradient check and no training-loss reduction evidence.
