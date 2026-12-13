# AGENTS.md · infer-bench 协作铁律

## 1. 角色与边界
- **Tech Lead / 质量仲裁者（人类用户）**：定 `SPEC.md` 与 Non-goals，在 Herdr 中派发任务单，审阅可验证证据与关键 diff，拍板合入或打回。
- **Architect / Reviewer（Antigravity）**：维护 `SPEC.md`、`src/infer_bench/schemas.py`、任务单 `tasks/` 与锁定验收测试 `tests/acceptance/`，并做分支一审。
- **Worker（DS 4.1 via `pi` / `claude` in Herdr worktree）**：领取单张 `tasks/Txx.md`，在独立 worktree 与分支内完成实现、单元测试与自验证。

## 2. 不可违背的 6 条铁律
1. **锁定文件禁止修改**：Worker 严禁修改 `tests/acceptance/**`、`src/infer_bench/schemas.py`、`SPEC.md`、`AGENTS.md`。如发现契约缺陷，立即停止并向 Tech Lead 报告，绝不许偷改测试凑绿。
2. **严格按任务单的文件边界作业**：只修改当前 `tasks/Txx.md` 允许修改的文件，不顺手重构无关模块，不塞入 Non-goals 功能。
3. **无证据不认完成（Verification-First）**：禁止只说“已完成 / 测试已通过”。交卷必须附上**实际执行命令 + 完整原始输出**（`uv run pytest -m <marker> -v`、`uv run pytest tests/unit -v`、`uv run ruff check .`）以及 `git status` + `git diff --stat`。
4. **禁止静默吞错与造假**：网络超时、断流、解析失败必须显式计入错误并分类；严禁通过 `sleep` 凑数或捕获异常返回假成功。
5. **Worktree / 分支隔离**：每张任务单必须在独立 git worktree 与特性分支（如 `feat/t01-mock-sse`）上开发，禁止直接在 `main` 提交。
6. **简洁无废话沟通**：交卷汇报只包含 4 块内容：① 改了哪些文件；② 验收命令与原始输出；③ 已知边界 / 未覆盖点；④ 请 Tech Lead 重点审阅的 1–2 个 diff 位置。
