# V7A · 真实模型目标探活、`llama-server` 托管与逐请求 Trace 引擎（Claude Code 专属任务单）

> **模型要求**：使用标准主力模型（**禁止使用 `fast` / `v4.1-flash-fast`**）。

## 1. 目标与边界
实现 `SPEC.md` §12.3，让 `infer-bench` 完整支持真实 OpenAI-compatible 推理服务（本机 `llama-server` 以及 OpenCode Go/Zen、OpenAI、DeepSeek、vLLM、SGLang 等远程服务）：目标探活、本机 `llama-server` 生命周期与模型 SHA-256 溯源、接通 V6B `dataset.py` 真实负载、支持推理模型 `reasoning_content` 首字 TTFT 口径与 `usage` 采集，并输出逐请求 `BenchmarkTrace`。

**允许修改的文件（仅限以下 2 个文件）**：
- `src/infer_bench/real_target.py`
- `tests/unit/test_v7_real_target.py`（新建，文件顶部必须标注 `pytestmark = pytest.mark.v7_real_target`）

**严禁修改（锁定文件与其它并行线文件）**：
- `SPEC.md`、`AGENTS.md`、`pyproject.toml`、`src/infer_bench/schemas.py`、`src/infer_bench/cli.py`、`src/infer_bench/runner.py`、`src/infer_bench/scenario.py`
- `tests/acceptance/**`
- `src/infer_bench/sim_bridge.py`、`scripts/v7_sim_parity_audit.py`、`src/infer_bench/parity_dashboard.py`

## 2. 必须实现的公开接口（`src/infer_bench/real_target.py`）
1. `resolve_openai_endpoint(target_url: str, suffix: str) -> str` 与 `resolve_server_root_endpoint(target_url: str, path: str) -> str`
   - 校验 `target_url` 为非空 `http://` 或 `https://` URL（否则抛 `ValueError`）。
   - `resolve_openai_endpoint`：去除 `target_url` 末尾 `/` 与 `suffix` 开头 `/`；若基址已以 `/v1` 结尾（如 `https://opencode.ai/zen/go/v1`、`https://api.openai.com/v1`）返回 `f"{base}/{clean_suffix}"`，否则返回 `f"{base}/v1/{clean_suffix}"`（严禁拼出 `/v1/v1/...`）。
   - `resolve_server_root_endpoint`：若去除末尾 `/` 后以 `/v1` 结尾则剥离 `/v1`，再拼 `/{clean_path}`（用于 `/health`、`/slots`）。
2. `compute_file_sha256(path: str | Path) -> str`
   - 流式分块（如 1 MiB）读取文件并计算小写 64 位十六进制 SHA-256（大 GGUF 模型不得一次性读入内存）；文件不存在抛 `FileNotFoundError`。
3. `LlamaServerConfig`、`build_llama_server_command(config: LlamaServerConfig) -> list[str]` 与 `LlamaServerProcess`
   - 校验 `port > 0`、`parallel >= 1`、`ctx_size >= 1`、`gpu_layers >= 0`、`startup_timeout_s > 0`。
   - `build_llama_server_command` 生成：`[config.executable, "-m", str(config.model_path), "--host", config.host, "--port", str(config.port), "-np", str(config.parallel), "-c", str(config.ctx_size), "-ngl", str(config.gpu_layers)]`，并根据 `cache_prompt` 追加 `--cache-prompt` 或 `--no-cache-prompt`，`slots` 追加 `--slots` 或 `--no-slots`，可选追加 `--alias`、`--api-key`。
   - `LlamaServerProcess`（`async def start() -> TraceProvenance`、`async def stop()`、`__aenter__`/`__aexit__`）：启动子进程并轮询 `/health` 至就绪；若进程提前退出或超时，必须清理子进程后抛 `RuntimeError`（错误信息脱敏 `api_key`）；就绪后返回包含 `source="measured"`、`runtime="llama-server"`、`runtime_version`（尽力读取 `--version`）、`model_path`、`model_sha256`、`server_args`、`cache_prompt` 的 `TraceProvenance`。
4. `async def probe_target(target_url: str, *, api_key: str | None = None, extra_headers: Mapping[str, str] | None = None, timeout_s: float = 5.0) -> TargetInfo`
   - 必须请求 `resolve_openai_endpoint(target_url, "models")`（附带 `Authorization: Bearer <api_key>` 与 `extra_headers`，`api_key` 优先生效）；非 2xx、非法 JSON 或缺失列表型 `data` 抛 `RuntimeError`/`ValueError`（脱敏 `api_key`），提取模型 ID 列表。
   - 尽力探测 `/health` 与 `/slots`（404/网络错误优雅忽略，不阻断标准云端 API）：
     - 若 `/health` 返回 2xx JSON 存入 `raw_health`；
     - 若 `/slots` 返回 2xx JSON 列表，识别 `runtime="llama-server"`，统计 `slots_total = len(slots)` 与 `slots_idle`（按 `is_processing is False` 或 `state == 0` 计空闲）。
5. `async def run_real_benchmark(...) -> BenchmarkTrace`
   - 提示词来源：
     - 若传入 `samples`：不得为空序列（为空抛 `ValueError`），每条 `DatasetSample` 转为 OpenAI `messages`（若有 `system_prompt` 则加首条 `{"role": "system", ...}`，再加 `{"role": "user", "content": sample.prompt}`），保留 `sample_id` 与 `prefix_group`；若有 `scenario.warmup_requests > 0`，按模循环 `samples` 发出预热请求且彻底丢弃其结果。
     - 若 `samples is None`：使用 `generate_prompts(scenario)` 与 `generate_warmup_prompts(scenario)`。
   - 请求体：`model`、`messages`、`stream: True`、`max_tokens`；`include_usage` 为 `None` 时默认 `True`（附 `"stream_options": {"include_usage": True}`）；若 `temperature is not None` 写入 `"temperature"`；若 `cache_prompt is not None` 写入 `"cache_prompt"`。
   - 复用字节级增量 `SSEStreamDecoder` 与 HTTP 非 2xx 优先、错误隔离硬规则：
     - **TTFT 口径**：
       - `ttft_mode="first_non_empty"`（默认）：首个非空 `delta.reasoning_content`（兜底 `delta.reasoning`）**或** `delta.content` 记为 `ttft_ms`；首个非空 `delta.content` 单独记为 `first_content_ms`；
       - `ttft_mode="content_only"`：仅首个非空 `delta.content` 记为 `ttft_ms`（同时也记 `first_content_ms`）；非法 `ttft_mode` 抛 `ValueError`。
     - 分别统计 `reasoning_chunks` 与 `content_chunks`；解析 `usage.prompt_tokens`、`usage.completion_tokens`（严格校验非负整数、拒 `bool`）以及 `usage.prompt_tokens_details.cached_tokens`（缺失时兜底检查 `timings.cache_n`）。
     - 最终 `output_tokens` 优先取 `usage.completion_tokens`，否则回退为总有效输出 chunk 数（按 `ttft_mode` 一致口径）。
     - 计算单请求 `arrival_offset_ms = (dispatched_at - benchmark_started) * 1000.0` 与单请求平均 `tpot_ms = (last_token_at - first_token_at) * 1000.0 / (final_tokens - 1)`（当 `final_tokens > 1` 且有有效首末 token 时间戳时，否则 `None`）。
     - 同时聚合出完全合规的 13 字段 `BenchmarkReport` 与完整 `BenchmarkTrace`（`schema_version="1.0"`、`provenance.source="measured"`、`provenance.ttft_mode=ttft_mode`）。
6. `write_trace(trace, out_path, *, api_key=None) -> Path` 与 `load_trace(path) -> BenchmarkTrace`
   - 自动创建父目录，UTF-8 JSON 落盘，非空 `api_key` 全文替换为 `***`；`load_trace` 反序列化并严格校验 `BenchmarkTrace.from_dict`。

## 3. 自验证与交卷要求（Verification-First）
完成后必须在当前独立分支提交（**不要合并到 `main`**），并在交卷汇报中贴出以下全部命令与原始输出：
```bash
uv run --no-sync ruff check .
uv run --no-sync pytest -m v7_real_target -v
INFER_BENCH_RUST_BIN=/Users/yunni/Projects/infer-bench/engines/rust/target/release/infer-bench-rs \
INFER_BENCH_CPP_BIN=/Users/yunni/Projects/infer-bench/engines/cpp/build/infer-bench-cpp \
uv run --no-sync pytest -q -m "not v7_sim_bridge and not v7_dashboard" -W error::DeprecationWarning -W error::ResourceWarning
git status --short
git diff --stat
```
