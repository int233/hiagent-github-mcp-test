# HiAgent GitHub MCP Test Repository

This repository is a small, reproducible project for testing the HiAgent GitHub MCP plugin.

The project simulates a course project for **类脑工程**. It implements a lightweight Leaky Integrate-and-Fire (LIF) neuron simulation and a toy spike-based classifier workflow. The repository is intentionally simple so that GitHub MCP tools can read files, issues, pull requests, changed files, comments, reviews, and commit history.

## Course Context

- Course: 类脑工程
- Chapter: 第3章 脉冲神经网络
- Task: 分析 LIF 模型参数对放电频率的影响
- Related concepts: LIF 神经元模型, 脉冲神经网络, 时间编码, 放电率编码, STDP 学习规则

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── src/
│   └── main.py
├── experiments/
│   └── snn_training_log.txt
├── reports/
│   └── experiment_report.md
├── docs/
│   ├── ISSUE_1.md
│   ├── PR_1.md
│   ├── REVIEW_COMMENT_1.md
│   └── SETUP_AND_MCP_TEST.md
└── patches/
    └── pr_1_lif_fix.diff
```

## Quick Start

```bash
pip install -r requirements.txt
python src/main.py
```

## Static Analysis Test Branch

This branch is intended to test the DoubleHelix static GitHub analysis flow for simple course projects that do not require GPU execution. The analyzer should be able to identify:

- a course/project objective in this README;
- an executable entry point in `src/main.py`;
- core logic encapsulated in `simulate_lif`;
- dependency information in `requirements.txt`;
- output metrics printed by `main`;
- minimum validation evidence in `tests/test_lif_simulation.py`.

Expected output:

```text
LIF simulation finished.
spike_count=...
mean_firing_rate_hz=...
```

## Why This Repository Is Useful for MCP Testing

Use this repository to test these GitHub MCP tools:

- `get_file_contents`: read `README.md`, `src/main.py`, and `experiments/snn_training_log.txt`.
- `list_commits`: inspect commit history after pushing multiple commits.
- `list_issues` and `get_issue`: create Issue #1 using `docs/ISSUE_1.md`.
- `list_pull_requests` and `get_pull_request`: create PR #1 using `docs/PR_1.md`.
- `get_pull_request_files`: apply `patches/pr_1_lif_fix.diff` in a branch and open a PR.
- `get_pull_request_comments` and `get_pull_request_reviews`: use `docs/REVIEW_COMMENT_1.md` as review content.

## Suggested Test Question for HiAgent

```text
请读取我的 GitHub 仓库中的 README.md 和 src/main.py，判断这个项目是否适合作为《类脑工程》中“分析 LIF 模型参数对放电频率的影响”的课程项目，并指出还缺少哪些实验记录。
```
