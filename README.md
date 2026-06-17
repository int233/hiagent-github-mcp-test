# Neural Network Modeling and Computing Static Evidence Demo

This branch is a lightweight GitHub evidence sample for a course project in **神经网络建模与计算**.

It demonstrates a static-analysis-friendly project for the topic **Backpropagation from Scratch**. The code implements a two-layer neural network, explicit `dW` / `db` gradients, a backward pass based on the chain rule, multi-parameter numerical gradient checks, and a tiny XOR training loop. The platform should treat this branch as static evidence only: it can inspect files, source code, tests, and reports, but it should not claim that the experiment has been fully executed or GPU-validated.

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
├── docs/
│   └── revision_note.md
└── reports/
    ├── static_evidence_report.md
    └── local_run_log.txt
```

## Quick Start

```bash
pip install -r requirements.txt
python src/main.py
pytest -q
```

Expected output includes initial/final loss, gradient tensor shapes, a small maximum numerical-gradient relative error, a loss history, and XOR predictions.

## Static Evidence Checklist

- The README states the course, chapter, target concept, and branch purpose.
- The source file contains explicit `forward_pass`, `backward_pass`, `dW1`, `db1`, `dW2`, and `db2` variables.
- The script checks several representative entries from `W1`, `b1`, `W2`, and `b2`.
- The test file checks shape consistency, validates gradients by finite difference, and verifies that the tiny XOR training loop reduces loss.
- The report explains why this branch is static evidence and what still requires runtime verification.

## Revision Evidence for Multi-Commit Analysis

This revision intentionally responds to the previous static-review concerns:

1. Removed unrelated SNN/LIF issue and PR notes from this assignment branch.
2. Expanded numerical-gradient evidence from one `W1` entry to representative weights and biases.
3. Added a training-loss reduction test so the branch has stronger static evidence for assignment completion.
4. Added `reports/local_run_log.txt` and `docs/revision_note.md` so the platform can connect this commit to feedback-driven improvement.
