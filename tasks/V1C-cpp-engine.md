# V1C · C++20 高并发压测引擎同题盲赛

## 1. 任务目标
在 `engines/cpp/` 下使用本机 Apple `clang++ -std=c++20` 与系统 `libcurl`（`-lcurl`，使用 `curl_multi` 异步事件循环，**零第三方网络依赖下载**）实现高性能 C++20 压测引擎 `engines/cpp/build/infer-bench-cpp`，与 Python / Rust 版本在 `scripts/v1_arena.py` 统一擂台同场对比。

## 2. 严格文件边界
- **允许创建 / 修改**：仅限 `engines/cpp/` 目录内部文件（如 `engines/cpp/CMakeLists.txt` 或 `Makefile`、`engines/cpp/src/**`、`engines/cpp/tests/**`）。
- **严禁修改**：`engines/cpp/` 之外的任何文件（包括 Python 源码、Rust 引擎、测试、脚本、场景、`SPEC.md`、`AGENTS.md`）。

## 3. 构建目标与契约要求
必须能在 `engines/cpp/build/` 下构建以下两个目标：
1. **Release 可执行文件**：`engines/cpp/build/infer-bench-cpp`（`-O3`），实现：
   `infer-bench-cpp run --scenario <path.yaml> --target <base_url> --out <report.json> [--api-key <key>]`
   - 解析与 `ScenarioConfig` 一致的 YAML 字段（含 `name`/`model`/`num_requests`/`max_concurrency`/`arrival_rate_rps`/`prompt_chars`/`shared_prefix_ratio`/`max_tokens`/`timeout_s`/`seed`）。
   - 生成与 Python / Rust 同语义的确定性 prompt（满足 `shared_prefix_ratio` 与 >= 64 字符共享前缀）。
   - 使用 `curl_multi`（`CURLMOPT_MAX_TOTAL_CONNECTIONS` / active handles <= `max_concurrency`）实现异步并发，支持 `arrival_rate_rps` 发包节奏与单请求 `timeout_s`。
   - 使用 `std::chrono::steady_clock` 单调时钟测量 TTFT（首个非空 `choices[0].delta.content`）、ITL 列表、E2E（收到 `data: [DONE]`）。
   - 增量按 `\n` 缓冲解析 SSE（兼容跨 chunk 半包/粘包，忽略空行与 `:` 注释行，必须收到 `data: [DONE]` 才记 `ok=true`），非 2xx/超时/断流/非法 JSON 严格隔离，绝不污染延迟分位数。
   - 线性插值分位数、`rps = completed_requests / duration_s`（goodput）、`output_tokens_per_sec = total_output_tokens / duration_s`，写出与 `src/infer_bench/schemas.py` 中 `BenchmarkReport.from_dict()` **完全兼容**的 JSON。
2. **Sanitizer 单测可执行文件**：`engines/cpp/build/infer-bench-cpp-tests`（`-fsanitize=address,undefined -g`），覆盖 SSE 半包/粘包解析、线性插值分位数、错误隔离、goodput `rps` 与确定性共享前缀生成，运行必须 0 ASan/UBSan 报错通过。

## 4. 机检验收命令（全部通过方可交卷）
```bash
# 1. 构建并运行 ASan/UBSan 单测
./engines/cpp/build/infer-bench-cpp-tests
# 2. 构建 Release 二进制并跑统一擂台
uv run python scripts/v1_arena.py --label v1-cpp -- engines/cpp/build/infer-bench-cpp
# 3. 确认主仓库测试与 Lint 仍全绿
uv run pytest -q -W error::DeprecationWarning -W error::ResourceWarning && uv run ruff check .
```

## 5. 交卷汇报
提交到分支 `feat/v1-cpp-engine`（注意 `.gitignore` 已忽略 `engines/cpp/build/`），并严格按 `AGENTS.md` 第 6 条汇报 4 块内容。
