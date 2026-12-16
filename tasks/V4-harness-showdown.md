# V4 · 矩阵压测与 SLO 战报流水线（三 Harness 同题盲赛）

## 1. 任务目标
实现 `src/infer_bench/suite.py` 并在 `src/infer_bench/cli.py` 中接入 `infer-bench suite` 子命令，支持基于单个 `suite.yaml` 一键编排「多引擎 × 多场景 × 多轮中位数 + 可选基线 SLO 门禁」，输出 `summary.json` 与 `report.md`，并编写完备的单元测试。

## 2. 严格文件边界
- **允许修改 / 新增**：
  - `src/infer_bench/suite.py`
  - `src/infer_bench/cli.py`
  - `tests/unit/test_v4_suite.py`（必须新增单测）
- **严禁修改**：
  - `tests/acceptance/**`、`src/infer_bench/schemas.py`、`src/infer_bench/engines.py`、`src/infer_bench/compare.py`、`src/infer_bench/runner.py`、`src/infer_bench/scenario.py`、`src/infer_bench/metrics.py`、`src/infer_bench/mock_server.py`、`engines/**`、`scripts/**`、`scenarios/**`、`SPEC.md`、`AGENTS.md`、`tests/unit/test_t03_cli_compare.py`、`tests/unit/test_v2b_cli_engines.py`。

## 3. 接口契约与必防陷阱
1. **`load_suite(path)`（`src/infer_bench/suite.py`）**：
   - 解析 `suite.yaml` 并校验全部字段（未知顶层字段、未知 `rules` 字段、未知 `case` 字段一律 `ValueError`）。
   - 必填：`name`（非空字符串）、`engines`（非空字符串列表，每项须属于 `("python", "rust", "cpp")`，保序去重）、`cases`（非空列表，每项含必填非空 `name`、必填非空 `scenario`、可选 `baseline`，`case.name` 不得重复）。
   - 校验：`rounds` 严格整数 `>= 1`（拒 `bool`），`warmup_rounds` 严格整数 `0 <= warmup_rounds < rounds`（拒 `bool`），`rules` 中各项阈值均须为非负有限数（拒 `bool`）。
   - 相对路径：`case.scenario` 与 `case.baseline` 若为相对路径，必须相对于 `suite.yaml` 所在目录解析并规范化。
2. **`aggregate_median_report(reports)`**：
   - 空列表抛出 `ValueError`。
   - 对数值字段取 `statistics.median`（整型计数字段四舍五入转 `int`）；对 `ttft_ms` / `itl_ms` / `e2e_ms`，**若任一计入轮次为 `None`，则该项中位数必须为 `None`（fail-closed）**；对 `errors` 取各轮键并集的中位数（>0 保留并按 key 排序）。
3. **`run_suite(config, *, out_dir, target_url=None, api_key=None)`**：
   - 确定最终 `resolved_target = target_url or config.target`（均缺失则抛 `ValueError`）。
   - 运行前先校验所有 `engines` 均可用（`resolve_engine(name, mode="run")` 缺失抛 `EngineUnavailableError`）、所有 `case.scenario` 可通过 `load_scenario`、所有非空 `case.baseline` 存在且可通过 `BenchmarkReport.from_dict` 解析（缺/坏文件抛清晰异常，由 CLI 映射退出码 `1`）。
   - 按 `cases × engines` 顺序执行：每个单元跑 `config.rounds` 轮，原始报告写入 `<out_dir>/runs/<case>__<engine>__round_<n>.json`（`n` 从 1 开始）。
   - 丢弃前 `warmup_rounds` 轮；若任一轮执行异常（如 `EngineExecutionError`），对该错误文本将 `api_key` 脱敏为 `***` 后记入 `failures`、`passed=False`、`median_report=None`，**不中断后续单元**。
   - 若所有轮次均成功：计算 `median_report`；有 `baseline` 时调用 `compare_reports(baseline, median_report, config.rules)`，无 `baseline` 时仍须校验 `median_report.error_rate <= config.rules.max_error_rate`。
   - 始终写出 `<out_dir>/summary.json`（`SuiteReport.to_dict()`）与 `<out_dir>/report.md`（`render_suite_markdown(report)`）。
4. **`render_suite_markdown(report)`**：
   - 返回干净可读的 Markdown 战报，必须包含套件名 `report.name`、总状态 `PASS` / `FAIL`、表格列出每个 `(case, engine)` 的状态与关键指标（TTFT P95、ITL P95、tok/s、rps、error_rate），以及失败项的逐条原因；严禁泄露 `api_key`。
5. **`infer-bench suite` CLI 接入（`src/infer_bench/cli.py`）**：
   - 新增 `suite` 子命令：`--config <suite.yaml>`（必填）、`--out-dir <dir>`（必填）、`--target <url>`（可选）、`--api-key <key>`（可选）。
   - 退出码硬约定：全部通过返回 `0`；存在单元运行失败或 SLO 回归返回 `2`；参数/配置/缺失引擎/缺失基线/IO 错误返回 `1`（单行 stderr 错误，绝不打印 traceback）。
   - 所有既有 `t03` / `v2b` CLI 行为与测试必须保持 100% 兼容。

## 4. 机检验收命令（全部通过方可交卷）
```bash
uv run --no-sync pytest -m v4_suite -v
uv run --no-sync pytest tests/unit/test_v4_suite.py tests/unit/test_t03_cli_compare.py tests/unit/test_v2b_cli_engines.py -v
uv run --no-sync pytest -v -W error::DeprecationWarning -W error::ResourceWarning
uv run --no-sync ruff check .
```

## 5. 交卷汇报
提交到当前特性分支（`feat/v4-pi` / `feat/v4-claude` / `feat/v4-codex`），并严格按 `AGENTS.md` 第 6 条汇报 4 块内容。
