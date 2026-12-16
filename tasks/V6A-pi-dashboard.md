# V6A · 离线 HTML/SVG 交互式战报生成器（`pi` 专属任务单）

## 1. 目标与边界
实现 `SPEC.md` §11.2 的零外部依赖单文件 HTML5 + 内联 SVG 战报生成器，自动识别并可视化 `run`（`BenchmarkReport`）、`suite`（`SuiteReport`）、`sweep`（`SweepReport`）三种 JSON 产物，确保离线可用、严格防 XSS 与密钥脱敏。

**允许修改的文件（仅限以下 2 个文件）**：
- `src/infer_bench/dashboard.py`
- `tests/unit/test_v6_dashboard.py`（新建，文件顶部必须标注 `pytestmark = pytest.mark.v6_dashboard`）

**严禁修改（锁定文件与其它并行线文件）**：
- `SPEC.md`、`AGENTS.md`、`pyproject.toml`、`src/infer_bench/schemas.py`、`src/infer_bench/cli.py`
- `tests/acceptance/**`
- `src/infer_bench/dataset.py`、`src/infer_bench/ci_gate.py`、`scripts/v6_e2e_redteam.py`

## 2. 必须实现的公开接口（`src/infer_bench/dashboard.py`）
1. `detect_report_kind(payload: dict[str, Any]) -> Literal["run", "suite", "sweep"]`
   - 必须校验 `payload` 为 `dict`；识别 `sweep`（含 `steps`/`concurrencies`/`rules`）、`suite`（含 `results`/`engines`/`rounds`）、`run`（含 `total_requests`/`output_tokens_per_sec`），未知结构抛出 `ValueError`。
2. `load_report_artifact(path: str | Path) -> tuple[ReportKind, BenchmarkReport | SuiteReport | SweepReport]`
   - 读取 UTF-8 JSON，调用 `detect_report_kind`，返回 `(kind, Report.from_dict(payload))`。
3. `render_dashboard_html(report: AnyReport, *, title: str | None = None, api_key: str | None = None) -> str`
   - 完整 HTML5 文档（`<!DOCTYPE html>`），**严禁任何外链 URL**（不得含 `<script src="http...">`、`<link href="http...">`、`@import url(http...)`）。
   - 至少包含内联 `<style>` 与内联 `<svg>` 数据可视化图表：
     - `SweepReport`：并发阶梯 vs TTFT P95 (ms) / tok/s SVG 折线图、安全拐点 KPI 卡（`max_safe_concurrency`、`peak_safe_tok_s`、SLO 阈值）、步骤明细表（含 `PASS`/`FAIL`）与失败原因；
     - `SuiteReport`：多引擎/多场景横向对比 SVG 柱状图、总体状态、矩阵表与失败原因；
     - `BenchmarkReport`：TTFT / ITL / E2E 分位数（p50/p95/p99）SVG 分布图、核心吞吐/错误率 KPI 卡与 `errors` 分类明细（支持延迟桶为 `None` 时安全渲染 `-`）。
   - **严格防 XSS**：所有外部字符串（标题、场景名、target_url、失败原因、错误键、引擎名）必须经过 `html.escape(..., quote=True)` 转义，禁止拼入未转义的 HTML/SVG 属性或正文。
   - **密钥脱敏**：当 `api_key` 为非空字符串时，将最终 HTML 中所有 `api_key` 替换为 `***`。
4. `write_dashboard_html(input_path: str | Path, out_path: str | Path, *, title: str | None = None, api_key: str | None = None) -> Path`
   - 加载、渲染，自动创建父目录，以 UTF-8 写出并返回 `Path(out_path)`。

## 3. 自验证与交卷要求（Verification-First）
完成后必须在当前分支独立提交（**不要合并到 `main`**），并在最后汇报中贴出以下全部命令与原始输出：
```bash
uv run --no-sync ruff check .
uv run --no-sync pytest -m v6_dashboard -v
INFER_BENCH_RUST_BIN=/Users/yunni/Projects/infer-bench/engines/rust/target/release/infer-bench-rs \
INFER_BENCH_CPP_BIN=/Users/yunni/Projects/infer-bench/engines/cpp/build/infer-bench-cpp \
uv run --no-sync pytest -q -m "not v6_dataset and not v6_ci_gate" -W error::DeprecationWarning -W error::ResourceWarning
git status --short
git diff --stat
```
