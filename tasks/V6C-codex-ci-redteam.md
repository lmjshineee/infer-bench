# V6C · CI 质量门禁导出器与全链路对抗红队（Codex CLI 专属任务单）

## 1. 目标与边界
实现 `SPEC.md` §11.4 的两部分生产级防御能力：
1. `src/infer_bench/ci_gate.py`：把 `compare` / `suite` / `sweep` 三种 JSON 报告统一转为可解析的 **JUnit XML** 与 **GitHub Actions Step Summary / PR Comment Markdown**，全链路严格脱敏与控制字符清洗；
2. `scripts/v6_e2e_redteam.py`：面向 `infer-bench suite`、`infer-bench sweep` 与 `ci_gate` 的端到端确定性对抗审计脚本。

**允许修改的文件（仅限以下 3 个文件）**：
- `src/infer_bench/ci_gate.py`
- `scripts/v6_e2e_redteam.py`
- `tests/unit/test_v6_ci_gate.py`（新建，文件顶部必须标注 `pytestmark = pytest.mark.v6_ci_gate`）

**严禁修改（锁定文件与其它并行线文件）**：
- `SPEC.md`、`AGENTS.md`、`pyproject.toml`、`src/infer_bench/schemas.py`、`src/infer_bench/cli.py`
- `tests/acceptance/**`
- `src/infer_bench/dashboard.py`、`src/infer_bench/dataset.py`

## 2. 必须实现的公开接口与脚本契约

### 2.1 `src/infer_bench/ci_gate.py`
1. `evaluate_ci_gate(payload: dict[str, Any], *, api_key: str | None = None) -> CiGateSummary`
   - 校验 `payload` 为 `dict`，自动识别三种结构（未知或字段非法抛出 `ValueError`）：
     - `compare`（含 `passed: bool`、`failures: list`、`metrics: dict`）：`total_checks = max(len(metrics), len(failures), 1)`，`failed_checks = len(failures)`；
     - `suite`（含 `results`/`engines`/`rounds`）：经 `SuiteReport.from_dict` 解析，`total_checks = len(report.results)`，`failed_checks = sum(not r.passed for r in report.results)`；
     - `sweep`（含 `steps`/`concurrencies`/`rules`）：经 `SweepReport.from_dict` 解析，`passed = report.max_safe_concurrency is not None`，`total_checks = len(report.steps)`，`failed_checks = sum(not s.passed for s in report.steps)`。
   - 若传入非空 `api_key`，`title` 与 `failures` 中所有 `api_key` 必须替换为 `***`。
2. `render_junit_xml(summary: CiGateSummary, payload: dict[str, Any], *, api_key: str | None = None) -> str`
   - 输出标准 JUnit XML（`<testsuite ...>` 内含逐项 `<testcase ...>`，失败项含 `<failure message="...">...</failure>`），保证 `xml.etree.ElementTree.fromstring` 严格解析通过，且 `<failure>` 数量等于 `summary.failed_checks`（且至少 1 个 `<testcase>`）。
   - 必须剔除 XML 1.0 非法控制字符（如 `\x00`–`\x08`, `\x0b`, `\x0c`, `\x0e`–`\x1f`）并对 `api_key` 脱敏。
3. `render_github_summary(summary: CiGateSummary, payload: dict[str, Any], *, api_key: str | None = None) -> str`
   - 输出 GitHub Actions Step Summary / PR 评论 Markdown，包含总体状态徽章（PASS/FAIL）、检查计数、结构化指标表（表格内换行与 `|` 必须转义）与失败明细，并对 `api_key` 全文脱敏。
4. `export_ci_gate(input_path: str | Path, *, junit_out: str | Path | None = None, markdown_out: str | Path | None = None, api_key: str | None = None) -> CiGateSummary`
   - 读取 JSON、计算 `CiGateSummary`，自动创建输出父目录并写出指定的 JUnit XML / Markdown 文件，回填 `junit_xml_path` / `markdown_path` 后返回。

### 2.2 `scripts/v6_e2e_redteam.py`
- CLI 契约：`uv run python scripts/v6_e2e_redteam.py [--json-out <path>]`
- 至少执行以下 4 项确定性对抗检查（每项返回 `{"name": str, "passed": bool, "failures": list[str]}`）：
  1. `secret_leak_audit`：对 `suite` 和 `sweep` 注入密钥 `--api-key`，校验失败退出、usage 报错、stdout/stderr/`summary.json`/`report.md` 均零泄露；
  2. `malicious_config_rejection`：未知字段 YAML、缺失场景/配置、负/NaN/Inf SLO 阈值、非法/重复并发阶梯均返回退出码 `1` 且 stderr 单行无 `Traceback`；
  3. `sweep_stop_and_no_safe_contract`：启用 `--stop-on-violation` 且零安全并发时返回退出码 `2`、`stopped_early=True`、跳过后续阶梯且原 YAML 字节零变更；
  4. `ci_gate_roundtrip_audit`：将真实产出的 `suite` 与 `sweep` `summary.json` 送入 `export_ci_gate`，严格用 `xml.etree.ElementTree.fromstring` 校验 JUnit XML 与 Markdown 零密钥泄露且计数准确。
- 退出码：`0` 全部检查通过；`2` 存在检查失败；`1` 参数或运行异常（无 `Traceback`）。

## 3. 自验证与交卷要求（Verification-First）
完成后必须在当前分支独立提交（**不要合并到 `main`**），并在最后汇报中贴出以下全部命令与原始输出：
```bash
uv run --no-sync ruff check .
uv run --no-sync pytest -m v6_ci_gate -v
uv run --no-sync python scripts/v6_e2e_redteam.py
INFER_BENCH_RUST_BIN=/Users/yunni/Projects/infer-bench/engines/rust/target/release/infer-bench-rs \
INFER_BENCH_CPP_BIN=/Users/yunni/Projects/infer-bench/engines/cpp/build/infer-bench-cpp \
uv run --no-sync pytest -q -m "not v6_dashboard and not v6_dataset" -W error::DeprecationWarning -W error::ResourceWarning
git status --short
git diff --stat
```
