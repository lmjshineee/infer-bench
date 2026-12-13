# T01 · Mock SSE Server（OpenAI 流式模拟与故障注入）

## 1. 任务目标
实现 `src/infer_bench/mock_server.py` 中的 `MockSSEServer`，提供一个确定性、可控延迟与可注入故障的本地 OpenAI-compatible 流式推理服务端，供无 GPU 环境下完整验收压测器。

## 2. 严格文件边界
- **允许修改 / 新增**：
  - `src/infer_bench/mock_server.py`
  - `tests/unit/test_t01_mock_server.py`（必须新增覆盖边界条件的单元测试）
- **严禁修改**：
  - `tests/acceptance/**`、`src/infer_bench/schemas.py`、`SPEC.md`、`AGENTS.md` 及其他模块文件。

## 3. 接口契约与必防陷阱
1. **HTTP 端点**：`POST /v1/chat/completions`
   - 仅当 `port == 0` 时由系统分配可用端口，并通过 `server.base_url` 返回完整 `http://<host>:<bound_port>`。
   - 当 `stream=false` 或缺失时可返回标准非流式 JSON（或明确返回 `400`），但验收重点是 `stream=true` 的标准 OpenAI SSE：
     - 响应头：`Content-Type: text/event-stream`、`Cache-Control: no-cache`。
     - 每个 token chunk：`data: {"id": "...", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "..."}, "finish_reason": null}]}\n\n`。
     - 结束帧：先发 `finish_reason: "stop"`（可选空 delta）或直接发送 `data: [DONE]\n\n`。
   - **关键**：每次写入一个 SSE 事件后必须 `await resp.drain()`，避免缓冲导致客户端 TTFT/ITL 测量失真！
2. **时序控制**：
   - 首个 token 前等待 `effective_ttft_ms / 1000.0`；后续相邻 token 间等待 `config.itl_ms / 1000.0`。
   - 输出 token 数优先取请求 JSON 中的 `max_tokens`（若未传则用 `config.default_output_tokens`）。
3. **前缀缓存命中模拟**：
   - 从 `messages` 拼接/提取用户 prompt 文本，取前 `config.prefix_len` 字符（长度需足够，例如 `>= config.prefix_len` 或整个文本非空）做 cache key。
   - 若该 prefix key 已出现过，则本次 `effective_ttft_ms = config.ttft_ms * config.prefix_cache_ttft_factor`，并使 `stats["prefix_cache_hits"] += 1`；否则记录该 prefix。
4. **故障注入**：
   - `config.fail_rate > 0`：按概率直接返回 HTTP `503` JSON 错误并累加 `stats["injected_failures"]`。
   - `config.disconnect_after_tokens is not None`：发送指定数量 token 后**不发送 `data: [DONE]`**，直接强制关闭底层连接（如 `resp.force_close()`），并累加 `stats["injected_disconnects"]`。
5. **`stats` 字典**：至少包含 `requests_total`、`prefix_cache_hits`、`injected_failures`、`injected_disconnects`。
6. **`stop()` 清理**：必须妥善关闭 `AppRunner` / `TCPSite`，保证无 `ResourceWarning` 或未关闭连接阻塞测试退出。

## 4. 机检验收命令（全部通过方可交卷）
```bash
uv run pytest -m t01 -v
uv run pytest tests/unit/test_t01_mock_server.py -v
uv run ruff check .
```

## 5. 交卷汇报格式
严格按 `AGENTS.md` 第 6 条给 4 块内容：① 修改文件列表；② 上述 3 条命令的完整原始输出 + `git diff --stat`；③ 已知边界；④ 最值得审的 1–2 处 diff。
