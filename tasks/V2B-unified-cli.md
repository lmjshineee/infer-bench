# V2B · 统一多引擎 CLI 入口

## 1. 任务目标
在 `src/infer_bench/cli.py` 中集成 V2A 多引擎调度器，新增 `engines` 子命令并为 `run` / `mock` 增加 `--engine` 与 `--engine-bin` 参数，使同一套 `infer-bench` CLI 可无缝驱动 Python / Rust / C++20 引擎并保持与 v0 100% 向后兼容。

## 2. 严格文件边界
- **允许修改 / 新增**：
  - `src/infer_bench/cli.py`
  - `tests/unit/test_v2b_cli_engines.py`（必须新增单测）
- **严禁修改**：
  - `tests/acceptance/**`、`src/infer_bench/schemas.py`、`src/infer_bench/engines.py`、`src/infer_bench/runner.py`、`src/infer_bench/mock_server.py`、`src/infer_bench/metrics.py`、`src/infer_bench/compare.py`、`src/infer_bench/scenario.py`、`engines/**`、`scripts/**`、`SPEC.md`、`AGENTS.md`、`tests/unit/test_t03_cli_compare.py`。

## 3. 接口契约与必防陷阱
1. **保持 v0 默认行为完全兼容**：
   - `run` 与 `mock` 的 `--engine` 默认值必须为 `"python"`，`--engine-bin` 默认 `None`；所有 `tests/unit/test_t03_cli_compare.py` 与 `tests/acceptance/test_v0_acceptance.py` 必须零修改继续通过。
2. **`infer-bench engines [--json]`**：
   - 调用 `discover_engines()`。
   - 若指定 `--json`，输出 `json.dumps([e.to_dict() for e in engines], indent=2, ensure_ascii=False)`。
   - 否则打印人类可读状态表，包含引擎名、可用状态、支持模式、来源（`source`）以及可执行路径或 `build_hint`。
3. **`infer-bench run` 扩展**：
   - 新增 `--engine`（可选 `python` / `rust` / `cpp` / `auto`，默认 `python`）与 `--engine-bin`（默认 `None`）。
   - 保持场景缺失/非法报错文案与 v0 一致（`scenario file not found:` / `invalid scenario ...:`）。
   - 通过 `resolve_engine(args.engine, mode="run", engine_bin=args.engine_bin)` 解析引擎，交由 `run_with_engine(...)` 执行。
   - 无论哪种引擎执行成功，都在 stdout 打印统一摘要表（包含 `engine` 行标明实际使用的 `engine.name`）和 `report written to: <out>`。
   - 捕获 `(EngineUnavailableError, EngineExecutionError, OSError, ValueError)`，以单行错误输出到 stderr 并返回退出码 `1`，绝不输出 traceback。
4. **`infer-bench mock` 扩展**：
   - 新增 `--engine`（可选 `python` / `rust` / `auto`，默认 `python`）与 `--engine-bin`（默认 `None`）。
   - 计算 `require_fault_injection = (args.fail_rate > 0.0 or args.disconnect_after_tokens is not None)`，调用 `resolve_engine(args.engine, mode="mock", engine_bin=args.engine_bin, require_fault_injection=require_fault_injection)`。
   - 若解析结果为 `python`，沿用现有 `_serve_mock`；若为 `rust`，调用 `serve_mock_subprocess(engine, config)`。
   - 引擎不可用、参数组合非法（如 `--engine rust` 搭配 `--fail-rate > 0` 或 `--engine auto --engine-bin ...`）或执行失败均返回退出码 `1`。

## 4. 机检验收命令（全部通过方可交卷）
```bash
uv run pytest -m v2b -v
uv run pytest tests/unit/test_v2b_cli_engines.py tests/unit/test_t03_cli_compare.py -v
uv run pytest -v -W error::DeprecationWarning -W error::ResourceWarning
uv run ruff check .
```

## 5. 交卷汇报
提交到分支 `feat/v2b-unified-cli`（需等待 `V2A` 合入 `main` 后切分支），并严格按 `AGENTS.md` 第 6 条汇报 4 块内容。
