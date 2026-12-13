# infer-bench

面向 OpenAI-compatible 流式推理接口的轻量本地压测与 SLO 回归评测 CLI。详见 [SPEC.md](SPEC.md) 与 [AGENTS.md](AGENTS.md)。

## 环境检查

```bash
uv sync
uv run ruff check .
uv run pytest
```

## Herdr + `pi` / `claude`（DS 4.1）派单手册

1. 启动 Herdr：

```bash
cd ~/Projects/infer-bench && herdr
```

2. 为任务单创建独立 worktree（例如 `T01`）：

```bash
herdr worktree create --cwd ~/Projects/infer-bench --branch feat/t01-mock-sse --label t01-mock
```

> 备选纯 Git 命令：`git worktree add ../infer-bench-t01 -b feat/t01-mock-sse`

3. 在新 pane 中启动 `pi` 或 `claude`（切换到 DS 4.1 模型），粘贴标准派单提示词模板：

```text
请先阅读 AGENTS.md、SPEC.md、src/infer_bench/schemas.py 和 tasks/T01-mock-sse-server.md。
严格遵守文件边界（不要改 tests/acceptance/ 和 schemas.py）。
完成实现与单元测试，直到以下命令全部通过，并把完整原始输出和 git diff --stat 贴给我验收：
1. uv run pytest -m t01 -v
2. uv run pytest tests/unit -v
3. uv run ruff check .
```

4. 交卷与合入：DS 4.1 跑绿并贴出完整证据后，让 Antigravity 对 `feat/t01-mock-sse` 做一审（diff + 验收复跑），Tech Lead 确认后合入 `main`：

```bash
git merge --no-ff feat/t01-mock-sse
```
