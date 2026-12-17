# V8C · 校准前后对比离线 HTML/SVG 战报（`pi` 专属任务单）

> **模型要求**：使用标准主力模型（**禁止使用 `fast` / `v4.1-flash-fast`**）。

## 1. 目标与边界
实现 `SPEC.md` §13.5，打造零外部网络依赖的单文件离线 HTML5 + 内联 SVG 校准对比战报渲染器，直观呈现 `MEASURED` vs `Before` vs `After` 三曲线收敛效果、`Fit` / `Holdout` 误差对比、Cost Model 参数变化表与可复制 TypeScript Profile 片段。

**允许修改的文件（仅限以下 2 个文件）**：
- `src/infer_bench/calibration_dashboard.py`
- `tests/unit/test_v8_calibration_dashboard.py`（新建，文件顶部必须标注 `pytestmark = pytest.mark.v8_dashboard`）

**严禁修改（锁定文件与其它并行线文件）**：
- `SPEC.md`、`AGENTS.md`、`pyproject.toml`、`src/infer_bench/schemas.py`、`src/infer_bench/cli.py`、`src/infer_bench/dashboard.py`、`src/infer_bench/parity_dashboard.py`
- `tests/acceptance/**`
- `src/infer_bench/ladder_runner.py`、`src/infer_bench/calibrator.py`、`scripts/v8_calibration_audit.py`

## 2. 必须实现的公开接口（`src/infer_bench/calibration_dashboard.py`）
1. `detect_calibration_report(payload: dict[str, Any]) -> bool`
   - 当且仅当 `payload` 为 `dict` 且匹配 `CalibrationReport` 结构时返回 `True`：包含非空字符串 `base_profile`、`calibrated_profile_id`、`measured_source`、`simulated_source`、`ts_profile_snippet`，映射型 `before_parity`、`after_parity`、`before_score`、`after_score`、`provenance`、`base_cost`、`calibrated_cost`，以及列表型 `fit_concurrencies`、`holdout_concurrencies`。
   - 必须与 `ParityReport`、`BenchmarkReport`、`SuiteReport`、`SweepReport` 明确区分（均返回 `False`）。
2. `load_calibration_report(path: str | Path) -> CalibrationReport`
   - 读取并解析 JSON，若非合法 `CalibrationReport`（含 `detect_calibration_report` 失败）抛出 `ValueError`。
3. `render_calibration_html(report: CalibrationReport, *, title: str | None = None, api_key: str | None = None) -> str`
   - 产出完整离线 HTML5 文档（`<!DOCTYPE html>` + `<style>` + 内联 `<svg>`）：
     - **严禁外部网络依赖**：绝不出现 `<script src=...>`, `<link href="http...">`, `@import url(http...)`；
     - **诚实与角色徽章**：清晰标出 `MEASURED`、`SIMULATED`、`Before`、`After`、门禁状态（`PASS`/`FAIL`）及每个并发阶梯的 `Fit` / `Holdout` 角色标签；
     - **核心指标卡**：展示 `before_score` → `after_score` 的 `fit_mape_pct`、`holdout_mape_pct`、`max_abs_err_pct`、优化评估次数 `evaluations` 与 `base_profile` → `calibrated_profile_id`；
     - **内联 SVG 图表**：
       1. 吞吐（tok/s）与 TTFT P95（ms）随并发变化的三曲线对比图（`MEASURED` vs `Before` vs `After`，标出 `Holdout` 并发）；
       2. 各并发阶梯校准前后绝对误差收敛对比柱状图；
     - **参数变化表与 TS 代码块**：渲染 `param_changes`（`name` / `before` / `after` / `rel_change_pct`）、`ts_profile_snippet` 代码块与 `failures`/`notes`；
     - **XSS 防护与密钥脱敏**：全部外部文本（标题、模型名、profile id、失败原因、notes、代码片段等）必须先脱敏非空 `api_key` 为 `***` 再经 `html.escape(..., quote=True)` 转义（绝不可出现未转义 `<script>`）。
4. `write_calibration_html(input_path: str | Path, out_path: str | Path, *, title: str | None = None, api_key: str | None = None) -> Path`
   - 加载 `input_path`，渲染并自动创建父目录写出 UTF-8 HTML 文件，返回 `Path(out_path)`。

## 3. 自验证与交卷要求（Verification-First）
完成后必须在独立 worktree/分支提交（**不要合并到 `main`**），并在交卷汇报中贴出以下全部命令与原始输出：
```bash
uv run --no-sync ruff check .
uv run --no-sync pytest -m v8_dashboard -v
uv run --no-sync pytest -q -m "not v8_ladder and not v8_calibrator" -W error::DeprecationWarning -W error::ResourceWarning
git status --short
git diff --stat
```
