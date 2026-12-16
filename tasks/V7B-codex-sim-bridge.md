# V7B · `llm_server` 回放桥、Real vs Sim 对账与对抗审计（Codex CLI 专属任务单）

> **模型要求**：使用标准主力模型（**禁止使用 `fast` / `v4.1-flash-fast`**）。

## 1. 目标与边界
实现 `SPEC.md` §12.4，将 `infer-bench` 实测产出的 `BenchmarkTrace` 与 `/Users/yunni/Projects/llm_server` 的无头调度模拟器（`src/cli/replay.ts`，已就位并通过 `pnpm check`）严格打通，提供：
1. `src/infer_bench/sim_bridge.py`：Trace → `RequestSpec` 强校验转换、子进程回放调用与 `simulated: true` 诚实校验、单次与多并发阶梯 Real vs Sim 对账引擎、误差门禁与 Markdown/JSON 产物输出；
2. `scripts/v7_sim_parity_audit.py`：4 项确定性离线对抗审计脚本。

**允许修改的文件（仅限以下 3 个文件）**：
- `src/infer_bench/sim_bridge.py`
- `scripts/v7_sim_parity_audit.py`
- `tests/unit/test_v7_sim_bridge.py`（新建，文件顶部必须标注 `pytestmark = pytest.mark.v7_sim_bridge`）

**严禁修改（锁定文件、其它并行线文件与 `llm_server` 仓库）**：
- `SPEC.md`、`AGENTS.md`、`pyproject.toml`、`src/infer_bench/schemas.py`、`src/infer_bench/cli.py`
- `tests/acceptance/**`
- `src/infer_bench/real_target.py`、`src/infer_bench/parity_dashboard.py`
- `/Users/yunni/Projects/llm_server/**`

## 2. 必须实现的公开接口与脚本契约

### 2.1 `src/infer_bench/sim_bridge.py`
1. `trace_to_sim_requests(trace: BenchmarkTrace, *, default_prefix_tokens: int | None = None) -> list[dict[str, Any]]`
   - 仅筛选 `trace.requests` 中 `ok is True` 的记录；若无成功请求，抛 `ValueError`。
   - **Fail-closed 校验**：
     - `request_id` 必须为非空唯一字符串；
     - `arrival_offset_ms` 必须为非负有限数；
     - `prompt_tokens` 必须为正整数（`None` / `<= 0` / `bool` 一律抛 `ValueError`，严禁猜测 token 数）；
     - `output_tokens` 必须为正整数（`<= 0` 抛 `ValueError`）。
   - 前缀映射：当 `rec.prefix_group` 为非空字符串且存在前缀 token 数（优先 `rec.prefix_tokens`，否则仅当 `rec.prefix_group == "shared"` 时回退 `default_prefix_tokens`）时，校验 `1 <= tokens <= prompt_tokens`（否则抛 `ValueError`），附带 `"prefix": {"key": rec.prefix_group, "tokens": tokens}`。
   - 返回与 `llm_server/src/cli/replay.ts` 完全匹配的 `[{"id", "arrivalTime", "promptTokens", "maxNewTokens", ("prefix")?}, ...]`。
2. `run_llm_server_replay(...) -> dict[str, SimSummarySnapshot]`
   - 校验 `requests` 非空，引擎参数（`max_batch_size`、`prefill_chunk_size`、`max_num_batched_tokens`、`kv_blocks`、`block_size`）均为正整数，`timeout_s > 0`，`schedulers` 非空且仅含 `"continuous-batching"` / `"fcfs"`。
   - 构造 JSON payload：
     ```json
     {
       "profile": "<profile>",
       "engine": {
         "maxBatchSize": 8,
         "prefillChunkSize": 512,
         "maxNumBatchedTokens": 4096,
         "kv": {"blockSize": 16, "totalBlocks": 2048}
       },
       "schedulers": ["continuous-batching", "fcfs"],
       "requests": [...]
     }
     ```
   - 通过 **stdin** 将 payload JSON 传给子进程：
     - 若 `replay_cmd` 非 `None`：直接执行 `list(replay_cmd)`；
     - 若 `replay_cmd` 为 `None`：检查 `Path(llm_server_dir) / "src" / "cli" / "replay.ts"` 存在（缺失抛 `FileNotFoundError`/`ValueError`），执行 `["node", "--import", "tsx", str(replay_ts), "--input", "-"]`（`cwd=str(llm_server_dir)`）。
   - **诚实校验**：子进程非 0 退出或超时抛 `RuntimeError`；解析 stdout JSON 后严格校验顶层 `simulated is True`、`costModelVersion` 非空字符串、以及每条 run 的 `summary.simulated is True`（任一违背立即抛 `ValueError`）；转换为 `dict[str, SimSummarySnapshot]` 返回。
3. `build_single_parity_report(trace: BenchmarkTrace, sim_runs: Mapping[str, SimSummarySnapshot], *, title: str | None = None, rules: ParityRules | None = None) -> ParityReport`
   - 必须包含 `sim_runs["continuous-batching"]`（缺失抛 `ValueError`），并校验所有 `SimSummarySnapshot.simulated is True`；可选读取 `sim_runs.get("fcfs")`。
   - 实测 6 项指标与模拟 CB 对账（**单请求 TPOT 同口径对齐**：`tpot_p50_ms` 须对所有成功请求非空 `rec.tpot_ms` 用 `compute_latency_stats` 求 `p50`，禁止拿展平的 `itl_ms` 冒充）：
     - `makespan_ms`（`trace.report.duration_s * 1000.0` vs `cb.makespan_ms`）
     - `ttft_p50_ms`（`trace.report.ttft_ms.p50` vs `cb.ttft_p50_ms`）
     - `ttft_p95_ms`（`trace.report.ttft_ms.p95` vs `cb.ttft_p95_ms`）
     - `tpot_p50_ms`（实测单请求 `tpot_ms` P50 vs `cb.tpot_p50_ms`）
     - `e2e_p95_ms`（`trace.report.e2e_ms.p95` vs `cb.e2e_p95_ms`）
     - `output_tokens_per_sec`（`trace.report.output_tokens_per_sec` vs `cb.output_tokens_per_sec`）
   - 误差公式：`abs_diff = simulated - measured`；当两者非 `None` 且 `measured > 0` 时 `rel_error_pct = (simulated - measured) / measured * 100.0`，否则 `None`。
   - 门禁判定（`ParityRules`）：校验非 `None` 阈值均为非负有限数；对每一项启用了阈值的指标，要求 `rel_error_pct is not None` 且 `abs(rel_error_pct) <= limit`，否则记入 `failures`（fail-closed）并置 `passed=False`。
4. `build_ladder_parity_report(step_traces, step_sim_runs, *, title=None, rules=None) -> ParityReport`
   - 校验 `step_traces` 非空、键为正整数并发度、且每个并发度都在 `step_sim_runs` 中有 `"continuous-batching"` 快照；按并发度升序构建 `ParityStepComparison` 列表。
   - 计算 `measured_peak_concurrency`（实测 `output_tokens_per_sec` 最高时的并发度，并列取较小并发度）与 `simulated_peak_concurrency`（模拟 CB `output_tokens_per_sec` 最高时的并发度）。
   - 若启用 `ParityRules`，逐阶梯校验并汇总 `passed` / `failures`。
5. `render_parity_markdown(report, *, api_key=None) -> str` 与 `write_parity_artifacts(report, out_dir, *, api_key=None) -> tuple[Path, Path]`
   - Markdown 必须明确标注 `MEASURED` vs `SIMULATED`、`cost_model_version`、门禁状态、指标对比表与失败原因；
   - `write_parity_artifacts` 创建 `out_dir` 并写出 `parity.json` 与 `parity.md`，返回 `(json_path, md_path)`；非空 `api_key` 在两份产物中全量替换为 `***`。

### 2.2 `scripts/v7_sim_parity_audit.py`
- CLI 契约：`uv run python scripts/v7_sim_parity_audit.py [--json-out <path>]`
- 至少覆盖 4 项确定性离线对抗检查（每项返回 `{"name": str, "passed": bool, "failures": list[str]}`）：
  1. `missing_token_counts_fail_closed`：缺失 `prompt_tokens` / `output_tokens <= 0` / 无成功请求必须抛 `ValueError`；
  2. `simulated_label_enforcement`：子进程返回 `simulated: false` 必须被拒收；
  3. `parity_math_and_gate_invariants`：单次与多并发阶梯误差数学符号、峰值拐点与门禁 fail-closed 不变量；
  4. `secret_redaction_audit`：`write_parity_artifacts` 与 `render_parity_markdown` 对 `api_key` 零泄露。
- 退出码：`0` 全过、`2` 存在违背、`1` 运行/参数错误（无 traceback）。

## 3. 自验证与交卷要求（Verification-First）
完成后必须在当前独立分支提交（**不要合并到 `main`**），并在交卷汇报中贴出以下全部命令与原始输出（可额外在单测中检测本机 `/Users/yunni/Projects/llm_server` 存在时跑一次真实 `replay.ts` 联调）：
```bash
uv run --no-sync ruff check .
uv run --no-sync pytest -m v7_sim_bridge -v
uv run --no-sync python scripts/v7_sim_parity_audit.py
INFER_BENCH_RUST_BIN=/Users/yunni/Projects/infer-bench/engines/rust/target/release/infer-bench-rs \
INFER_BENCH_CPP_BIN=/Users/yunni/Projects/infer-bench/engines/cpp/build/infer-bench-cpp \
uv run --no-sync pytest -q -m "not v7_real_target and not v7_dashboard" -W error::DeprecationWarning -W error::ResourceWarning
git status --short
git diff --stat
```
