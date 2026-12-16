# V5 · 并发阶梯扫频与 SLO 饱和拐点寻优（`v4.1-flash-fast` × 三 Harness 同题盲赛）

## 1. 任务目标
实现 `src/infer_bench/sweep.py` 并在 `src/infer_bench/cli.py` 中接入 `infer-bench sweep` 子命令，支持按递增并发阶梯自动压测并校验绝对 SLO 上限、找出最大安全并发 `max_safe_concurrency` 与峰值安全吞吐 `peak_safe_tok_s`，输出 `summary.json` 与 `report.md`，并编写完备的单元测试。

## 2. 严格文件边界
- **允许修改 / 新增**：
  - `src/infer_bench/sweep.py`
  - `src/infer_bench/cli.py`
  - `tests/unit/test_v5_sweep.py`（必须新增单测，并加 `pytestmark = pytest.mark.v5_sweep`）
- **严禁修改**：
  - `tests/acceptance/**`、`src/infer_bench/schemas.py`、`src/infer_bench/engines.py`、`src/infer_bench/suite.py`、`src/infer_bench/compare.py`、`src/infer_bench/runner.py`、`src/infer_bench/scenario.py`、`src/infer_bench/metrics.py`、`src/infer_bench/mock_server.py`、`engines/**`、`scripts/**`、`scenarios/**`、`SPEC.md`、`AGENTS.md`、`tests/unit/test_t03_cli_compare.py`、`tests/unit/test_v2b_cli_engines.py`、`tests/unit/test_v4_suite.py`。

## 3. 接口契约与必防陷阱
1. **`parse_concurrencies(raw)`（`src/infer_bench/sweep.py`）**：
   - 解析逗号分隔的严格正整数列表，必须非空、无重复、按升序返回（如 `"8, 2, 4"` → `[2, 4, 8]`）。
   - 任何空串、空项、`<= 0`、小数、非数字或重复值均抛出 `ValueError`。
2. **`evaluate_step_slo(report, rules)`**：
   - 检查所有非 `None` 阈值（均为包含上限 `<=`）：`error_rate <= rules.max_error_rate`、`ttft_ms.p95 <= max_ttft_p95_ms`、`itl_ms.p95 <= max_itl_p95_ms`、`e2e_ms.p95 <= max_e2e_p95_ms`。
   - 一次性收集全部违背原因返回；若某项延迟阈值非 `None` 而报告对应延迟桶为 `None`，必须 fail-closed 记入失败原因。
3. **`run_sweep(...)`**：
   - 校验参数：`concurrencies` 非空/全为正整数/无重复（按升序执行）、`rules` 各项阈值非负且有限、`target_url` 非空、`load_scenario(scenario_path)` 合法、`resolve_engine(engine, mode="run", engine_bin=engine_bin)` 可用、输出目录与 `steps/` 可写（任何前置配置问题直接抛异常由 CLI 映射为退出码 `1`，不启动任何压测）。
   - **关键陷阱（保留 v3 全部场景字段，不修改原 YAML）**：为每个并发阶梯 `c` 在临时目录写出覆写 `max_concurrency = c` 的场景 YAML，必须完整保留原场景的全部字段（含 `warmup_requests`、`include_usage`、`extra_headers` 等），严禁改动用户的原始场景文件。
   - 逐阶梯调用 `run_with_engine`，原始报告写入 `<out_dir>/steps/c<c>.json`；若某阶梯执行异常，脱敏 `api_key`（替换为 `***`）记入该步 `failures`、`passed=False`、`report=None`。
   - 若启用 `stop_on_violation=True` 且当前阶梯 `passed=False` 且仍有未执行的后续阶梯，立即中止后续阶梯并置 `stopped_early=True`（否则 `stopped_early=False`）。
   - 汇总：`max_safe_concurrency` 为所有 `passed=True` 阶梯中的最大 `concurrency`（无则 `None`）；`peak_safe_tok_s` 为所有 `passed=True` 阶梯中 `report.output_tokens_per_sec` 的最大值（无则 `0.0`）。
   - 写出 `<out_dir>/summary.json`（`SweepReport.to_dict()`）与 `<out_dir>/report.md`（`render_sweep_markdown(report)`），全链路确保 `api_key` 绝不泄露到 stdout、stderr、`summary.json` 或 `report.md`。
4. **`render_sweep_markdown(report)`**：
   - 返回干净可读的 Markdown 容量战报，包含场景名、引擎、目标 URL、容量结论（`max_safe_concurrency` / `peak_safe_tok_s` / `stopped_early`）、各并发阶梯明细表（含 `PASS`/`FAIL`、TTFT P95、ITL P95、E2E P95、tok/s、rps、error_rate）及失败原因（表格单元格转义 `|` 与换行）。
5. **`infer-bench sweep` CLI 接入（`src/infer_bench/cli.py`）**：
   - 新增 `sweep` 子命令：`--scenario`、`--target`、`--concurrencies`、`--out-dir`（均必填）以及 `--engine`（默认 `python`）、`--engine-bin`、`--api-key`、`--max-ttft-p95-ms`、`--max-itl-p95-ms`、`--max-e2e-p95-ms`、`--max-error-rate`（默认 `0.01`）、`--stop-on-violation`。
   - 退出码硬约定：`max_safe_concurrency is not None` 返回 `0`；`max_safe_concurrency is None` 返回 `2`；参数/配置/缺失引擎/IO 错误返回 `1`（单行 stderr，绝不输出 traceback）。
   - 既有 `t03` / `v2b` / `v4_suite` CLI 行为与测试必须保持 100% 兼容。

## 4. 机检验收命令（全部通过方可交卷）
> 提示：独立 worktree 中若未编译 `engines/` 原生二进制，严禁修改 `engines/**`，可在跑全量测试时通过只读环境变量 `INFER_BENCH_RUST_BIN` 与 `INFER_BENCH_CPP_BIN` 指向主仓库 `/Users/yunni/Projects/infer-bench` 已有产物。

```bash
uv run pytest -m v5_sweep -v
uv run pytest tests/unit/test_v5_sweep.py tests/unit/test_t03_cli_compare.py tests/unit/test_v2b_cli_engines.py tests/unit/test_v4_suite.py -v
INFER_BENCH_RUST_BIN=/Users/yunni/Projects/infer-bench/engines/rust/target/release/infer-bench-rs \
INFER_BENCH_CPP_BIN=/Users/yunni/Projects/infer-bench/engines/cpp/build/infer-bench-cpp \
uv run pytest -v -W error::DeprecationWarning -W error::ResourceWarning
uv run ruff check .
```

## 5. 交卷汇报
提交到当前特性分支（`feat/v5-pi` / `feat/v5-claude` / `feat/v5-codex`），并严格按 `AGENTS.md` 第 6 条汇报 4 块内容。
