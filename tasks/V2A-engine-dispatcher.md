# V2A · 多引擎发现与子进程调度器

## 1. 任务目标
实现 `src/infer_bench/engines.py` 中的全部公共契约函数与异常，完成 Python / Rust（`infer-bench-rs`）/ C++20（`infer-bench-cpp`）引擎发现、优先级解析、命令拼装、外部子进程执行与报告校验，并编写覆盖核心边界的单元测试。

## 2. 严格文件边界
- **允许修改 / 新增**：
  - `src/infer_bench/engines.py`
  - `tests/unit/test_v2a_engines.py`（必须新增单测）
- **严禁修改**：
  - `tests/acceptance/**`、`src/infer_bench/schemas.py`、`src/infer_bench/cli.py`、`src/infer_bench/runner.py`、`src/infer_bench/mock_server.py`、`src/infer_bench/metrics.py`、`src/infer_bench/compare.py`、`src/infer_bench/scenario.py`、`engines/**`、`scripts/**`、`SPEC.md`、`AGENTS.md`。

## 3. 接口契约与必防陷阱
1. **引擎发现（`discover_engine` / `discover_engines`）**：
   - `discover_engines` 按固定顺序返回 `("python", "rust", "cpp")` 的 `EngineInfo` 列表；`python` 始终为 `available=True, executable=None, modes=("run", "mock"), source="builtin", build_hint=None`。
   - 原生引擎查找优先级（仅接受普通文件且具备可执行权限 `path.is_file() and os.access(path, os.X_OK)`，绝不能把带 `+x` 的目录判为可执行）：
     1. `engine_bin`（`source="override"`）
     2. 环境变量 `INFER_BENCH_RUST_BIN` / `INFER_BENCH_CPP_BIN`（非空时生效，`source="env"`）
     3. 仓库本地构建产物（`source="workspace"`：`rust` 先查 `engines/rust/target/release/infer-bench-rs` 再查 `debug`；`cpp` 查 `engines/cpp/build/infer-bench-cpp`）
     4. `PATH`（`source="path"`）
   - **隔离与 Fail-Closed**：当调用方显式传入 `env` 时，调用 `shutil.which(..., path=env.get("PATH", ""))` 避免宿主 `os.environ["PATH"]` 泄漏；当 `engine_bin` 或非空环境变量路径无效时，必须立即返回 `available=False, executable=None, source="override"|"env"`，**严禁**回退到 `workspace` 或 `PATH`。
   - 对 `python` 传 `engine_bin` 或传入未知引擎名时抛出 `ValueError`。
2. **解析策略（`resolve_engine`）**：
   - `mode` 仅允许 `"run"` 或 `"mock"`；`choice` 超出对应模式的合法选择时抛出 `ValueError`。
   - `choice="auto"` 或 `choice="python"` 时若传了 `engine_bin`，抛出 `ValueError`。
   - `auto` 顺序：`run` 为 `rust -> cpp -> python`；`mock` 无故障注入时为 `rust -> python`，若 `require_fault_injection=True` 则直接选择 `python`。
   - 显式 `rust` + `mode="mock"` + `require_fault_injection=True` 必须抛出 `EngineUnavailableError`。
   - 显式原生引擎不可用时抛出 `EngineUnavailableError`，错误信息中须包含对应 `BUILD_HINTS[name]`。
3. **命令拼装与执行（`build_run_command` / `run_with_engine` / `build_mock_command` / `serve_mock_subprocess`）**：
   - `build_run_command`：当 `api_key` 为 `None` 或空串 `""` 时**不传** `--api-key`（Rust/C++ 均拒绝空值）。
   - `run_with_engine`：运行前先调用 `load_scenario(scenario_path)` 校验 YAML；`python` 引擎直接调用 `asyncio.run(run_benchmark(...))` 并写入 `out_path`（自动创建父目录）；原生引擎通过 `subprocess.run` 执行，若退出码非 0 抛出 `EngineExecutionError`，且错误文本中必须将 `api_key` 脱敏为 `***`；退出码为 0 后读取 `out_path` 并用 `BenchmarkReport.from_dict(...)` 校验结构合法性，缺失或非法均抛 `EngineExecutionError`。
   - `build_mock_command`：显式传递 `--host`、`--port`、`--ttft-ms`、`--itl-ms`、`--output-tokens`、`--prefix-factor`；若 `fail_rate > 0` 或 `disconnect_after_tokens is not None` 抛出 `EngineUnavailableError`。
   - `serve_mock_subprocess`：启动原生 mock 子进程并把 `SIGINT`/`SIGTERM` 转发给子进程（注意非主线程中 `signal.signal` 可能抛 `ValueError`，需安全忽略，并在 `finally` 中恢复原 handler），确保退出前回收子进程并返回退出码。

## 4. 机检验收命令（全部通过方可交卷）
```bash
uv run pytest -m v2a -v
uv run pytest tests/unit/test_v2a_engines.py -v
uv run ruff check .
```

## 5. 交卷汇报
提交到分支 `feat/v2a-engine-dispatcher`，并严格按 `AGENTS.md` 第 6 条汇报 4 块内容。
