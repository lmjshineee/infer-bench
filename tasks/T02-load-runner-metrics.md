# T02 · 场景加载、指标聚合与异步压测器

## 1. 任务目标
实现场景配置读取与确定性 prompt 生成（`scenario.py`）、延迟分位数统计与错误隔离汇总（`metrics.py`），以及面向 OpenAI SSE 的高并发异步压测引擎（`runner.py`）。

## 2. 严格文件边界
- **允许修改 / 新增**：
  - `src/infer_bench/scenario.py`
  - `src/infer_bench/metrics.py`
  - `src/infer_bench/runner.py`
  - `tests/unit/test_t02_runner_metrics.py`（必须新增离线单元测试：分位数边界、粘包/跨 chunk SSE 解析、非 2xx/超时/断连隔离）
- **严禁修改**：
  - `tests/acceptance/**`、`src/infer_bench/schemas.py`、`src/infer_bench/mock_server.py`、`SPEC.md`、`AGENTS.md`。

## 3. 接口契约与必防陷阱
1. **`scenario.py`**：
   - `load_scenario(path)`：读取 YAML 并校验关键参数（`num_requests > 0`、`max_concurrency > 0`、`0.0 <= shared_prefix_ratio <= 1.0`、`timeout_s > 0`），返回 `ScenarioConfig`。
   - `generate_prompts(scenario)`：使用 `random.Random(scenario.seed)` 确定性生成 `num_requests` 条长度近似 `scenario.prompt_chars` 的 prompt；其中前 `round(num_requests * shared_prefix_ratio)`（至少保证比例覆盖）共享同一段长度 >= 64 的前缀，其余使用各自独立前缀，保证每次调用输出完全一致。
2. **`metrics.py`**：
   - `compute_latency_stats(values)`：空列表返回 `None`；非空按线性插值（或清晰一致的分位数算法）计算 `count / mean / p50 / p95 / p99 / min / max`。
   - `aggregate_report(...)`：**错误隔离硬规则**——仅对 `ok=True` 的记录统计 `ttft_ms`、`itl_ms`（展平所有成功请求的 `itl_ms` 列表）、`e2e_ms` 与 `output_tokens`；`ok=False` 的记录只计入 `failed_requests`、`error_rate` 与 `errors[error_type]`，绝不进入延迟分位数。
3. **`runner.py`**：
   - 使用 `time.perf_counter()` 单调时钟计时。
   - 用 `asyncio.Semaphore(scenario.max_concurrency)` 控制最大并发；若配置了 `arrival_rate_rps`，按速率节奏发包。
   - **SSE 解析陷阱**：网络 chunk 可能半行切分或一次包含多行 `data:`！必须按 `\n` 行缓冲增量解析；忽略空行与 `:` 注释行。
   - 仅统计首个非空 `choices[0].delta.content` 为 TTFT 触发点；后续非空 content chunk 记录与上一 token 的差值进 `itl_ms`。
   - 必须收到 `data: [DONE]` 才可标记 `ok=True`；若流提前 EOF（未见 `[DONE]`）、HTTP 状态码 >= 400、JSON 解析失败或 `asyncio.TimeoutError` / `aiohttp.ClientError`，一律标记 `ok=False` 并填写明确 `error_type`（如 `incomplete_stream` / `http_503` / `timeout` / `client_error` / `invalid_json`）。

## 4. 机检验收命令
```bash
uv run pytest -m t02 -v
uv run pytest tests/unit/test_t02_runner_metrics.py -v
uv run ruff check .
```

## 5. 交卷汇报格式
严格按 `AGENTS.md` 第 6 条汇报完整命令输出与 `git diff --stat`。
