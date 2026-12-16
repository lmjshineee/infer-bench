# V7C · Real vs Sim 离线可视化战报（`pi` 专属任务单）

> **模型要求**：使用标准主力模型（**禁止使用 `fast` / `v4.1-flash-fast`**）。

## 1. 目标与边界
实现 `SPEC.md` §12.5 的零外部依赖单文件 HTML5 + 内联 SVG 可视化渲染器，面向 `ParityReport`（单次突发 Real vs Sim 对比 & 多并发阶梯拐点对比）及可选附带的 `BenchmarkTrace`（思维链 vs 正文拆分、前缀缓存命中），做到诚实区分实测与模拟、离线可打开、严格防 XSS 与密钥脱敏。

**允许修改的文件（仅限以下 2 个文件）**：
- `src/infer_bench/parity_dashboard.py`
- `tests/unit/test_v7_parity_dashboard.py`（新建，文件顶部必须标注 `pytestmark = pytest.mark.v7_dashboard`）

**严禁修改（锁定文件与其它并行线文件）**：
- `SPEC.md`、`AGENTS.md`、`pyproject.toml`、`src/infer_bench/schemas.py`、`src/infer_bench/cli.py`、`src/infer_bench/dashboard.py`
- `tests/acceptance/**`
- `src/infer_bench/real_target.py`、`src/infer_bench/sim_bridge.py`、`scripts/v7_sim_parity_audit.py`

## 2. 必须实现的公开接口（`src/infer_bench/parity_dashboard.py`）
1. `detect_parity_report(payload: dict[str, Any]) -> bool`
   - 安全判定 `payload` 是否符合 `ParityReport` 结构：须为 `dict`，含非空 `measured_source`、`simulated_source`、`cost_model_version`、`provenance`（映射）且 `kind in ("single", "ladder")`，其余任何结构（含 `BenchmarkReport` / `SuiteReport` / `SweepReport`）返回 `False` 且不崩溃。
2. `load_parity_report(path: str | Path) -> ParityReport`
   - 读取 UTF-8 JSON，若非合法 `ParityReport` 抛出 `ValueError`，否则通过 `ParityReport.from_dict(payload)` 返回强类型对象。
3. `render_parity_html(report: ParityReport, *, trace: BenchmarkTrace | None = None, title: str | None = None, api_key: str | None = None) -> str`
   - 完整单文件 HTML5 文档（`<!DOCTYPE html>`），内联 `<style>` 与内联 `<svg>`，**严禁任何外链 URL**（不得出现 `<script src="http...">`、`<link href="http...">`、`@import url(http...)`）。
   - **视觉与信息架构**：
     - 顶部清晰展示 `MEASURED`（实测）与 `SIMULATED`（`llm_server` 模拟）双源徽章、总体门禁状态（`PASS` / `FAIL`）、`cost_model_version` 与 `provenance` 溯源信息（模型、量化/SHA-256、runtime、温度/前缀缓存设置）；
     - `report.kind == "single"`：
       - Real vs Sim (Continuous Batching) vs Sim (FCFS) 分组对比内联 SVG 柱状图（TTFT / TPOT / E2E / Makespan / tok/s）；
       - 带符号相对误差 `%` 指标明细表与失败原因列表（缺失值安全渲染为 `-`）。
     - `report.kind == "ladder"`：
       - 并发阶梯双曲线内联 SVG：同一坐标系叠加 Real 实测曲线与 Sim (CB) 曲线（吞吐 `tok/s` 与 `TTFT P95 ms`），显式标注 `measured_peak_concurrency` 与 `simulated_peak_concurrency` 饱和拐点偏移；
       - 逐并发阶梯实测 vs 模拟明细表。
     - 若传入 `trace: BenchmarkTrace`：
       - 额外渲染 Trace 剖析区：统计并可视化 `reasoning_chunks`（思维链）vs `content_chunks`（正文）占比、`cached_tokens` / `prefix_group` 前缀命中概况，以及单请求延迟摘要。
   - **安全铁律**：
     - 全部外部文本（标题、模型名、目标 URL、失败原因、notes、server_args、request_id）必须经过 `html.escape(..., quote=True)` 转义，杜绝任何原始 `<script>` / `onerror=` 注入；
     - 非空 `api_key` 在最终 HTML 输出中全部替换为 `***`。
4. `write_parity_html(input_path: str | Path, out_path: str | Path, *, trace_path: str | Path | None = None, title: str | None = None, api_key: str | None = None) -> Path`
   - 加载 `ParityReport`（及可选 `trace_path` 经 `BenchmarkTrace.from_dict` 反序列化），调用 `render_parity_html`，自动创建父目录，以 UTF-8 写出并返回 `Path(out_path)`。

## 3. 自验证与交卷要求（Verification-First）
完成后必须在当前独立分支提交（**不要合并到 `main`**），并在交卷汇报中贴出以下全部命令与原始输出：
```bash
uv run --no-sync ruff check .
uv run --no-sync pytest -m v7_dashboard -v
INFER_BENCH_RUST_BIN=/Users/yunni/Projects/infer-bench/engines/rust/target/release/infer-bench-rs \
INFER_BENCH_CPP_BIN=/Users/yunni/Projects/infer-bench/engines/cpp/build/infer-bench-cpp \
uv run --no-sync pytest -q -m "not v7_real_target and not v7_sim_bridge" -W error::DeprecationWarning -W error::ResourceWarning
git status --short
git diff --stat
```
