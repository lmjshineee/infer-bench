# V1E · C++20 多线程分片优化（Claude Code 挑战赛）

## 1. 任务目标
在 `engines/cpp/` 现有 C++20 单线程 `curl_multi` 引擎（6,000 请求 × 200 并发下耗时 **0.982s**、**99,144 tok/s**、TTFT P95 **12.20ms**、峰值内存 **22.8MB**）基础上进行**多线程分片优化**，直接挑战同场景下的 Rust 多线程 Tokio 版（**0.686s**、**142,388 tok/s**、TTFT P95 **8.40ms**、峰值内存 **30.4MB**）。

## 2. 严格文件边界
- **允许修改 / 新增**：仅限 `engines/cpp/` 目录内部文件。
- **严禁修改**：`engines/cpp/` 之外的任何文件（Python、Rust、测试、脚本、场景、`SPEC.md`、`AGENTS.md`）。

## 3. 优化与契约要求
1. **多线程并发架构**：
   - 将请求与全局并发上限 `max_concurrency` 合理分片到多个 worker 线程（每个线程运行独立的 `curl_multi` 事件循环并开启 HTTP/1.1 keep-alive 连接复用，或同等零第三方依赖的高性能原生异步方案），充分释放多核 CPU 并避免锁竞争。
   - 若设置了 `arrival_rate_rps`，仍需保持全局发包节奏；全局在途并发数不得超过 `max_concurrency`。
2. **契约 100% 兼容**：
   - 保持 `infer-bench-cpp run --scenario <yaml> --target <url> --out <json> [--api-key <key>]` 接口与 `BenchmarkReport` JSON 格式完全不变。
   - 保持 `std::chrono::steady_clock` 计时、SSE 增量行缓冲解析、`data: [DONE]` 成功判定、错误隔离与 goodput `rps`。
3. **无数据竞争与内存安全**：
   - 保留并扩展 `engines/cpp/build/infer-bench-cpp-tests`（`-fsanitize=address,undefined -g`），补充多线程聚合/并发安全单测，确保 ASan + UBSan 0 报错。
   - 保留 `engines/cpp/build/infer-bench-cpp`（`-O3`）Release 构建。

## 4. 机检验收命令（全部通过方可交卷）
```bash
# 1. 编译并通过 ASan/UBSan 单测
make -C engines/cpp test
# 2. 编译 Release 并跑统一擂台（含长时 6000 请求靶机自测）
make -C engines/cpp
uv run python scripts/v1_arena.py --label v1-cpp-mt -- engines/cpp/build/infer-bench-cpp
# 3. 确认主仓库测试与 Lint 仍全绿
uv run pytest -q -W error::DeprecationWarning -W error::ResourceWarning && uv run ruff check .
```
并请用 `engines/rust/target/release/infer-bench-rs mock --host 127.0.0.1 --port 0 --ttft-ms 5 --itl-ms 1 --output-tokens 16 --prefix-factor 1.0` 作为靶机实测跑一轮 `scenarios/v1_sustained.yaml`（6000/6000 零失败）。

## 5. 交卷汇报
提交到分支 `feat/v1-cpp-mt`，并严格按 `AGENTS.md` 第 6 条汇报 4 块内容。
