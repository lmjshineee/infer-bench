# V8A · 一键并发阶梯采集与前缀缓存 A/B 对照（Claude Code 专属任务单）

> **模型要求**：使用标准主力模型（**禁止使用 `fast` / `v4.1-flash-fast`**）。

## 1. 目标与边界
实现 `SPEC.md` §13.3，补齐一键多并发阶梯实测 Trace 采集（远程目标或托管本机 `llama-server`）与前缀缓存 A/B 自动对照能力，让 V7 的「手工逐档 `run` + 拼接 `--step`」升级为可复用、可验证、无副作用的一键闭环产物。

**允许修改的文件（仅限以下 2 个文件）**：
- `src/infer_bench/ladder_runner.py`
- `tests/unit/test_v8_ladder_runner.py`（新建，文件顶部必须标注 `pytestmark = pytest.mark.v8_ladder`）

**严禁修改（锁定文件与其它并行线文件）**：
- `SPEC.md`、`AGENTS.md`、`pyproject.toml`、`src/infer_bench/schemas.py`、`src/infer_bench/cli.py`、`src/infer_bench/real_target.py`、`src/infer_bench/sim_bridge.py`
- `tests/acceptance/**`
- `src/infer_bench/calibrator.py`、`scripts/v8_calibration_audit.py`、`src/infer_bench/calibration_dashboard.py`

## 2. 必须实现的公开接口（`src/infer_bench/ladder_runner.py`）
1. `LADDER_SCHEMA_VERSION = "1.0"`
2. `parse_ladder_concurrencies(raw: str | Sequence[int]) -> list[int]`
   - 支持逗号分隔字符串（如 `"8, 1, 4, 2"`）或整数序列（如 `[16, 2, 4]`）；
   - 校验非空、无重复、全部为严格正整数（拒绝 `bool`、浮点、`<= 0`、空串或非数字），返回升序列表。
3. `write_ladder_manifest(manifest: LadderManifest, out_path: str | Path, *, api_key: str | None = None) -> Path` 与 `load_ladder_manifest(path: str | Path) -> LadderManifest`
   - 自动创建父目录，UTF-8 JSON 落盘，非空 `api_key` 全文替换为 `***`；
   - `load_ladder_manifest` 解析 JSON 并通过 `LadderManifest.from_dict` 严格校验结构。
4. `load_ladder_traces(manifest_path: str | Path) -> dict[int, BenchmarkTrace]`
   - 读取 `manifest_path` 对应的 `LadderManifest`，对每个 step 按 `trace_path`（相对路径以 `manifest_path.parent` 为基准解析，绝对路径直接使用）加载 `BenchmarkTrace`，返回 `{concurrency: trace}` 映射（升序保留、缺失文件或非法 Trace fail-closed 抛错）。
5. `async def run_concurrency_ladder(...) -> LadderManifest`
   - 校验 `target_url` 与 `llama_config` **互斥且二选一**（同为 `None` 或同非 `None` 抛 `ValueError`）；
   - 若传入 `llama_config`，先校验并在整个阶梯期间通过 `async with LlamaServerProcess(llama_config) as prov:` 复用同一个托管 `llama-server` 实例；若传入 `target_url`，执行 `probe_target` 验证可达性与脱敏；
   - 严禁原地修改传入 `scenario: ScenarioConfig`（为每个并发阶梯 `c` 克隆并覆写 `max_concurrency=c`）；
   - 按升序执行每档 `run_real_benchmark(...)`，分别写出 `<out_dir>/steps/c<c>_trace.json`（`write_trace(..., api_key=api_key)`）与 `<out_dir>/steps/c<c>_report.json`（13 字段 `BenchmarkReport` JSON，同样脱敏 `api_key`）；
   - 汇总 `LadderStepEntry` 列表与 `LadderManifest`，写出 `<out_dir>/manifest.json` 并返回 `LadderManifest`（路径、URL、provenance、notes 中不得残留明文 `api_key`）。
6. `async def run_prefix_cache_ab(...) -> PrefixCacheComparison`
   - 校验 `target_url` 与 `llama_config` 互斥且二选一；
   - 依次执行 `cache_prompt=False`（cold）与 `cache_prompt=True`（warm）两轮 `run_real_benchmark`（不修改入参 `scenario`）；
   - 写出 `<out_dir>/cold_trace.json`、`<out_dir>/warm_trace.json` 与 `<out_dir>/prefix_cache_ab.json`（全量脱敏 `api_key`）；
   - 计算 `cold_ttft_p50_ms`、`warm_ttft_p50_ms`、`cold_ttft_p95_ms`、`warm_ttft_p95_ms`、`ttft_p50_speedup = cold_ttft_p50_ms / warm_ttft_p50_ms`（分母 > 0 时）、`ttft_p50_reduction_pct = (cold - warm) / cold * 100.0`（分母 > 0 时）、`warm_cached_tokens_total`、`warm_prompt_tokens_total`（汇总 `ok=True` 请求的 `cached_tokens` / `prompt_tokens`）与 `warm_cache_hit_rate`（`warm_cached_tokens_total / warm_prompt_tokens_total`）。

## 3. 自验证与交卷要求（Verification-First）
完成后必须在独立 worktree/分支提交（**不要合并到 `main`**），并在交卷汇报中贴出以下全部命令与原始输出：
```bash
uv run --no-sync ruff check .
uv run --no-sync pytest -m v8_ladder -v
uv run --no-sync pytest -q -m "not v8_calibrator and not v8_dashboard" -W error::DeprecationWarning -W error::ResourceWarning
git status --short
git diff --stat
```
