# V1B · Rust 高并发压测引擎同题盲赛

## 1. 任务目标
在 `engines/rust/` 下用 Rust（Tokio 异步运行时）实现高性能同构压测 CLI 二进制 `engines/rust/target/release/infer-bench-rs`，支持在 `scripts/v1_arena.py` 统一擂台上与 Python 版同台竞技，并输出与 `src/infer_bench/schemas.py` 中 `BenchmarkReport` **完全一致**的 JSON 报告。

## 2. 严格文件边界
- **允许创建 / 修改**：仅限 `engines/rust/` 目录内部文件（如 `engines/rust/Cargo.toml`、`engines/rust/Cargo.lock`、`engines/rust/src/**`）。
- **严禁修改**：`engines/rust/` 之外的任何文件（包括 Python 源码、测试、脚本、场景、`SPEC.md`、`AGENTS.md`）。

## 3. 功能与契约要求
1. **CLI 接口**：`infer-bench-rs run --scenario <path.yaml> --target <base_url> --out <report.json> [--api-key <key>]`。
2. **场景读取与确定性 Prompt**：读取与 `ScenarioConfig` 相同的 YAML 字段；按 `num_requests` 与 `shared_prefix_ratio` 生成 >= 64 字符共享前缀的确定性 prompt（长度约 `prompt_chars`）。
3. **高并发与时钟**：
   - 使用 `tokio::sync::Semaphore` 严格限制 `max_concurrency`；若设置 `arrival_rate_rps` 则按速率发包；应用单请求 `timeout_s`。
   - 使用 `std::time::Instant` 单调时钟测量 TTFT（首个非空 `choices[0].delta.content`）、ITL 列表与 E2E（收到 `data: [DONE]`）。
4. **SSE 增量行解析与错误隔离**：
   - 兼容网络 chunk 跨行/半包/粘包，忽略空行与 `:` 注释行，必须收到 `data: [DONE]` 才记 `ok = true`。
   - 非 2xx、超时、断流、非法 JSON 一律记 `ok = false` 与 `error_type`，绝不污染延迟分位数。
5. **指标与 JSON 输出**：
   - 线性插值分位数（`count/mean/p50/p95/p99/min/max`），`rps = completed_requests / duration_s`（goodput），`output_tokens_per_sec = total_output_tokens / duration_s`。
   - 写出 JSON 必须能直接通过 Python `BenchmarkReport.from_dict(...)` 反序列化校验。
6. **Rust 单元测试**：在 `cargo test` 中覆盖 SSE 半包/粘包解析、分位数计算、错误隔离与 goodput `rps`。

## 4. 机检验收命令（全部通过方可交卷）
```bash
cargo test --manifest-path engines/rust/Cargo.toml
cargo build --release --manifest-path engines/rust/Cargo.toml
uv run python scripts/v1_arena.py --label v1-rust -- engines/rust/target/release/infer-bench-rs
uv run pytest -v -W error::DeprecationWarning -W error::ResourceWarning && uv run ruff check .
```

## 5. 交卷汇报
提交到分支 `feat/v1-rust-engine`，并严格按 `AGENTS.md` 第 6 条汇报 4 块内容。
