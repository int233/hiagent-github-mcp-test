# PR #1: Add CLI parameters and tests for LIF simulation

## Summary

This PR improves the LIF neuron simulation so that students can run parameterized experiments from the command line.

## Changes

- Add command-line arguments for `input_current`, `tau_m`, `threshold`, and `total_time`.
- Add basic validation for simulation parameters.
- Add tests for low-current and high-current firing behavior.
- Add a short parameter-scan note for later experiment-report revision.

## Course Relevance

This PR supports the course task:

> 分析 LIF 模型参数对放电频率的影响

The change makes it easier to observe how input current affects spike count and mean firing rate.

## Suggested HiAgent Test Prompt

```text
请读取这个 PR 的变更文件，判断它是否解决了 Issue #1，并说明它对《类脑工程》课程项目进展有什么价值。
```
