# V1D · Rust 高并发靶机（`infer-bench-rs mock`）

## 1. 任务目标
为 `engines/rust/` 中的 `infer-bench-rs` 新增高性能 `mock` 子命令，解除 Python `MockSSEServer` 在高并发长时压测中的吞吐天花板，以便客观测出 Python / Rust / C++ 三家客户端的真实性能上限。

## 2. 严格文件边界
- **允许修改 / 新增**：仅限 `engines/rust/` 目录内部文件。
- **严禁修改**：`engines/rust/` 之外的任何文件。

## 3. 功能与契约要求
1. **CLI 接口**：
   `infer-bench-rs mock [--host 127.0.0.1] [--port 0] [--ttft-ms 5] [--itl-ms 1] [--output-tokens 8] [--prefix-factor 1.0]`
2. **HTTP/1.1 Keep-Alive + OpenAI SSE 流式响应**：
   - 使用 Tokio / Hyper 异步服务端支持 `POST /v1/chat/completions`（`stream=true`），**必须支持 HTTP/1.1 keep-alive 连接复用**，避免 200 并发长时压测耗尽本地端口。
   - 按 `ttft_ms` / `itl_ms`（及 `prefix_factor` 前缀缓存模拟）逐帧写出并 flush `data: {"id":...,"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":...},"finish_reason":null}]}\n\n`，最后写出 `finish_reason: "stop"` 与 `data: [DONE]\n\n`。
   - 兼容 `max_tokens` 覆盖 `output_tokens`。
3. **启动信号与优雅退出**：
   - 绑定端口后立即向标准输出打印并 flush 一行：`infer-bench-rs mock listening on http://<host>:<port>`。
   - 优雅响应 `SIGINT` / `SIGTERM` 退出（退出码 `0`）。
4. **单元测试与兼容性**：
   - 保留现有 `run` 子命令与全部既有 Rust 测试通过；新增针对 `mock` 子命令的测试（SSE 帧格式、`[DONE]`、延迟计时与连接复用）。

## 4. 机检验收命令（全部通过方可交卷）
```bash
cargo test --manifest-path engines/rust/Cargo.toml
cargo build --release --manifest-path engines/rust/Cargo.toml
uv run pytest -q -W error::DeprecationWarning -W error::ResourceWarning && uv run ruff check .
```
并实测用 release 版 `infer-bench-rs mock` + `infer-bench-rs run` 跑通 `scenarios/v1_high_conc.yaml`（600/600 零错误）。

## 5. 交卷汇报
提交到分支 `feat/v1-rust-mock`，并严格按 `AGENTS.md` 第 6 条汇报 4 块内容。
