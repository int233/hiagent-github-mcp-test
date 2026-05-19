# GitHub MCP 测试仓库创建说明

## 1. 新建 GitHub 仓库

建议仓库名：

```text
hiagent-github-mcp-test
```

建议设置为 private 或 public 均可，但需要确保 HiAgent GitHub MCP 插件有访问权限。

## 2. 推送 main 分支基础文件

在本目录执行：

```bash
git init
git add .
git commit -m "Initial LIF simulation project"
git branch -M main
git remote add origin https://github.com/<owner>/hiagent-github-mcp-test.git
git push -u origin main
```

## 3. 创建 Issue #1

在 GitHub 页面手动创建 Issue，标题和正文使用：

```text
docs/ISSUE_1.md
```

## 4. 创建测试 PR

创建分支：

```bash
git checkout -b fix/lif-parameterized-cli
git apply patches/pr_1_lif_fix.diff
git add .
git commit -m "Add CLI parameters and tests for LIF simulation"
git push -u origin fix/lif-parameterized-cli
```

然后在 GitHub 页面创建 PR，标题和正文使用：

```text
docs/PR_1.md
```

## 5. 添加 Review 评论

在 PR 的 Review 或普通评论中使用：

```text
docs/REVIEW_COMMENT_1.md
```

## 6. 建议测试的 GitHub MCP 工具

### get_file_contents

读取：

```text
README.md
src/main.py
experiments/snn_training_log.txt
reports/experiment_report.md
```

### list_issues / get_issue

读取 Issue #1。

### list_pull_requests / get_pull_request

读取 PR #1。

### get_pull_request_files

检查 PR #1 是否包含：

```text
src/main.py
tests/test_lif_model.py
reports/pr_1_parameter_scan_notes.md
```

### get_pull_request_comments / get_pull_request_reviews

读取 PR 评论或 Review 评论，确认插件能返回评论正文。
