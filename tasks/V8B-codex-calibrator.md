# V8B · `llm_server` Cost Model 校准拟合器与对抗审计（Codex CLI 专属任务单）

> **模型要求**：使用标准主力模型（**禁止使用 `fast` / `v4.1-flash-fast`**）。

## 1. 目标与边界
实现 `SPEC.md` §13.4，基于真实多并发阶梯 `BenchmarkTrace` 与 `sim_bridge.run_llm_server_replay(..., cost_overrides=...)` 构建闭环 Cost Model 参数校准器，严格隔离 `holdout_concurrencies` 防止过拟合泄露，并交付 4 项离线确定性红队审计脚本 `scripts/v8_calibration_audit.py`。

**允许修改的文件（仅限以下 3 个文件）**：
- `src/infer_bench/calibrator.py`
- `scripts/v8_calibration_audit.py`
- `tests/unit/test_v8_calibrator.py`（新建，文件顶部必须标注 `pytestmark = pytest.mark.v8_calibrator`）

**严禁修改（锁定文件与其它并行线文件）**：
- `SPEC.md`、`AGENTS.md`、`pyproject.toml`、`src/infer_bench/schemas.py`、`src/infer_bench/cli.py`、`src/infer_bench/sim_bridge.py`
- `tests/acceptance/**`
- `src/infer_bench/ladder_runner.py`、`src/infer_bench/calibration_dashboard.py`

## 2. 必须实现的公开接口
### `src/infer_bench/calibrator.py`
1. 常量：
   - `CALIBRATION_SCHEMA_VERSION = "1.0"`
   - `ALLOWED_COST_KEYS = ALLOWED_COST_MODEL_KEYS`
   - `DEFAULT_OBJECTIVE_METRICS = ("output_tokens_per_sec", "ttft_p95_ms", "tpot_p50_ms", "e2e_p95_ms")`
   - `DEFAULT_TUNABLE_PARAMS = ("decodeFlopsPerSecond", "decodeMsPerRequest", "decodeBaseMs", "prefillBaseMs", "prefillMsPerToken", "stepOverheadMs")`
2. `split_fit_holdout_concurrencies(concurrencies: Sequence[int], *, holdout_concurrencies: Sequence[int] | None = None) -> tuple[list[int], list[int]]`
   - 校验 `concurrencies` 非空、无重复、全为严格正整数并升序规范化；
   - `holdout_concurrencies is None` 且 `len(sorted_c) >= 4` 时，取内部偶位索引 `[sorted_c[i] for i in range(1, len(sorted_c) - 1, 2)]`（如 `[1,2,4,8,16]` → fit `[1,4,16]`、holdout `[2,8]`）；`len < 4` 时 `holdout=[]`；
   - 显式传入 `holdout_concurrencies` 时校验非重复正整数、为 `concurrencies` 子集且 `fit` 非空，否则抛 `ValueError`。
3. `score_parity_report(parity: ParityReport, *, concurrencies: Sequence[int] | None = None, objective_metrics: Sequence[str] = DEFAULT_OBJECTIVE_METRICS) -> CalibrationMetricScore`
   - 校验 `objective_metrics` 非空且均为合法指标名，校验 `parity.steps` 覆盖指定 `concurrencies`（未指定时取全部步骤）；
   - 对每个选定步骤 × 每个目标指标提取 `ParityMetricDelta.rel_error_pct`，若缺失或为 `None`/非有限值必须 fail-closed 抛 `ValueError`；
   - 计算平均绝对误差 `fit_mape_pct`（以及最大绝对误差 `max_abs_err_pct`；`holdout_mape_pct=None` 由上层按需填充）。
4. `render_ts_cost_profile_snippet(profile_id, label, cost, *, provenance_device=..., provenance_model=..., provenance_runtime=..., provenance_source=..., limitations=()) -> str`
   - 渲染可直接贴入 `llm_server/src/core/cost-profiles.ts` 的 TypeScript `CostProfile` 对象字面量，包含 `id`、`label`、`cost`、`provenance`、`limitations`（并对字符串安全转义）。
5. `calibrate_cost_model(...) -> CalibrationReport`
   - **Fail-closed 输入校验**：
     - 校验 `step_traces` 非空、键为正整数；`base_profile` 与 `calibrated_profile_id` 为非空字符串；
     - 校验 `base_cost` 中所有键属于 `ALLOWED_COST_KEYS`，值均为有限非 `bool` 数值且满足物理/ConfigError 约束（如 `prefillMsPerToken > 0`、`decodeMsPerRequest > 0`、其余 cost 项 `>= 0`，若设 `decodeFlopsPerRequest`/`decodeFlopsPerSecond` 必须成对且严格 `> 0`）；
     - 校验 `tunable_params` 非空、无重复、且均在 `base_cost` 与 `ALLOWED_COST_KEYS` 中；校验 `max_evaluations >= 1`。
   - **严格留出集隔离（No Holdout Leakage）**：
     - **阶段 1（基线）**：用 `base_cost` 在全部阶梯运行一次 `run_llm_server_replay` 并构建 `before_parity`，计算 `before_score`（含 `fit_mape_pct`、`holdout_mape_pct`、`max_abs_err_pct`）；
     - **阶段 2（纯 Fit 集优化）**：仅提取 `fit_traces = {c: step_traces[c] for c in fit_concurrencies}`，通过坐标搜索 / 对数尺度多步长模式搜索（如乘子 `[0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 2.0]` 逐轮细化，严守 `max_evaluations` 预算）最小化 `fit_concurrencies` 上的 `score_parity_report`（`fit_mape_pct`）。**严禁在阶段 2 中调用或评估任何 `holdout_concurrencies`**；
     - **阶段 3（冻结后终评）**：锁定最优 `calibrated_cost` 后，再在全量阶梯运行一次 `after_parity` 与 `after_score`（此时才独立计算 `holdout_mape_pct`），生成 `param_changes`、`ts_profile_snippet`，若提供 `rules` 则按 `after_parity.passed` 设 `passed`（否则取 `after_score.fit_mape_pct <= before_score.fit_mape_pct`）。
6. `render_calibration_markdown(report: CalibrationReport, *, api_key: str | None = None) -> str` 与 `write_calibration_artifacts(report, out_dir, *, api_key=None) -> tuple[Path, Path]`
   - 写出 `<out_dir>/calibration.json` 与 `<out_dir>/calibration.md`，全量脱敏非空 `api_key` 为 `***`。

### `scripts/v8_calibration_audit.py`
- CLI 契约：`uv run --no-sync python scripts/v8_calibration_audit.py [--json-out <path>]`，退出码 `0` 全过、`2` 违背不变量、`1` 运行/参数错误（单行 stderr，无 traceback）；
- `--json-out` 输出 `{"passed": bool, "checks": [{"name": ..., "passed": bool, "failures": [...]}]}`，必须覆盖 4 项审计：
  1. `invalid_cost_bounds_fail_closed`
  2. `holdout_isolation_no_leakage`
  3. `simulated_label_and_monotonic_fit_invariants`
  4. `secret_redaction_audit`

## 3. 自验证与交卷要求（Verification-First）
完成后必须在独立 worktree/分支提交（**不要合并到 `main`**），并在交卷汇报中贴出以下全部命令与原始输出：
```bash
uv run --no-sync ruff check .
uv run --no-sync pytest -m v8_calibrator -v
uv run --no-sync python scripts/v8_calibration_audit.py
uv run --no-sync pytest -q -m "not v8_ladder and not v8_dashboard" -W error::DeprecationWarning -W error::ResourceWarning
git status --short
git diff --stat
```
