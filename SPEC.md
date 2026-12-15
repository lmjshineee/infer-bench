# infer-bench · v0 Spec

## 1. 目标（v0）
构建面向 OpenAI-compatible 流式推理接口（`POST /v1/chat/completions`，`stream=true`）的轻量本地压测与 SLO 回归评测 CLI。

- 内置确定性本地 Mock SSE Server（无 GPU 即可全闭环验证 TTFT / ITL / 前缀缓存加速 / 断连错误注入）。
- 支持 YAML 场景配置，统计 TTFT / ITL(TPOT) / E2E / 吞吐 / 错误率（P50 / P95 / P99）。
- 支持两次 JSON 报告的自动 SLO 回归对比门禁（`compare` 子命令）。

## 2. 明确 Non-goals（v0 严禁做）
- 不做 Web UI / Dashboard。
- 不做分布式多机压测。
- 不实现真实推理引擎本身。
- 不兼容非 OpenAI 协议。
- 不做数据库持久化。

## 3. v1 路线（v0 跑绿后再启动）
同题盲赛：用 Rust 或 C++ 重写压测引擎，与 v0 Python 实现对比高并发下的客户端自身开销，由 Tech Lead 依据基准证据拍板。

## 4. CLI 契约

```text
infer-bench mock [--host 127.0.0.1] [--port 8080] [--ttft-ms 80] [--itl-ms 20] [--output-tokens 8] [--prefix-factor 0.25] [--fail-rate 0.0] [--disconnect-after-tokens N]
infer-bench run --scenario <path.yaml> --target <base_url> --out <report.json> [--api-key <key>]
infer-bench compare <baseline.json> <candidate.json> [--max-ttft-p95-pct 15] [--max-itl-p95-pct 15] [--max-throughput-drop-pct 10] [--max-error-rate 0.01]
```

`compare` 退出码约定：
- `0`：全部 SLO 门禁通过。
- `2`：触发任意一项 SLO 回归失败。
- `1`：参数错误、文件缺失或 JSON 格式非法等运行时错误。

## 5. 核心指标定义与错误隔离硬规则
- **TTFT（Time To First Token）**：发出请求到收到首个非空 `choices[0].delta.content` token chunk 的耗时（ms）。
- **ITL（Inter-Token Latency）**：同一请求内相邻两个有效 token chunk 之间的时间间隔列表（ms）；汇总时展平所有成功请求的 ITL 样本计算分位数。
- **E2E（End-to-End）**：发出请求到收到 `data: [DONE]` 的总耗时（ms）。
- **错误隔离硬规则**：HTTP 非 2xx、超时、流中途断连（未收到 `[DONE]`）、非法 JSON 均记为失败请求（`ok=False`），计入 `failed_requests` 与 `error_rate`，**绝对不得**污染 `ttft_ms`、`itl_ms`、`e2e_ms` 分位数，也不得被静默丢弃。

## 6. 共享契约
全部配置、请求记录、报告与对比结构以 `src/infer_bench/schemas.py` 为唯一真理源。

## 7. v2 路线：统一多引擎 CLI 集成

### 7.1 v2 目标
在统一 `infer-bench` CLI 入口下无缝调度 Python / Rust（`infer-bench-rs`）/ C++20（`infer-bench-cpp`）压测与 Mock 引擎，输出完全同构的 `BenchmarkReport` JSON，并保持 `compare` 跨引擎互操作。

### 7.2 v2 明确 Non-goals（严禁做）
- 不在 `infer-bench run` / `mock` 运行时自动编译 Rust/C++ 二进制（缺失必须明确报错并给出构建命令）。
- 不修改 `BenchmarkReport` 既有 13 个字段（保持 Python / Rust / C++ 报告 100% 字段兼容）。
- 显式指定原生引擎（`--engine rust` / `--engine cpp`）缺失时，严禁静默降级回 Python。
- 不做 Web UI、不做分布式压测、不改变 v0 既有默认行为（`run` / `mock` 默认 `--engine python`）。

### 7.3 v2 CLI 契约

```text
infer-bench engines [--json]
infer-bench run --scenario <path.yaml> --target <base_url> --out <report.json> [--api-key <key>] [--engine python|rust|cpp|auto] [--engine-bin <path>]
infer-bench mock [--host 127.0.0.1] [--port 8080] [--ttft-ms 80] [--itl-ms 20] [--output-tokens 8] [--prefix-factor 0.25] [--fail-rate 0.0] [--disconnect-after-tokens N] [--engine python|rust|auto] [--engine-bin <path>]
```

### 7.4 引擎发现优先级与 Fail-Closed 规则
按以下顺序发现原生引擎可执行文件（须为普通文件且具备可执行权限）：
1. `--engine-bin <path>`（`source="override"`）：仅适用于显式原生引擎（`rust` / `cpp`）；若路径不存在、非普通文件或无执行权限，立即判定不可用（不回退）。与 `--engine auto` 或 `--engine python` 同用报参数/配置错（退出码 `1`）。
2. 环境变量 `INFER_BENCH_RUST_BIN` / `INFER_BENCH_CPP_BIN`（`source="env"`，非空时生效）：仅检查该路径；若不可执行立即判定不可用（不回退）。
3. 仓库本地构建产物（`source="workspace"`）：
   - `rust`：`engines/rust/target/release/infer-bench-rs` → `engines/rust/target/debug/infer-bench-rs`
   - `cpp`：`engines/cpp/build/infer-bench-cpp`
4. `PATH` 查找（`source="path"`）：`infer-bench-rs` / `infer-bench-cpp`。
5. 均未命中则 `available=False`、`executable=None`、`source=None`，并返回对应 `build_hint`。

### 7.5 `--engine auto` 选择规则
- `run`：`rust` → `cpp` → `python`（取首个可用引擎）。
- `mock`：无故障注入时 `rust` → `python`；若启用了 `--fail-rate > 0` 或 `--disconnect-after-tokens`，`auto` 自动选择 `python`（因 Rust mock 不支持故障注入）；若显式 `--engine rust` 搭配故障注入参数，必须 fail-closed 返回退出码 `1`。

### 7.6 执行与安全契约
- 外部引擎运行前必须先校验场景 YAML；`api_key` 为空字符串或 `None` 时不向子进程传递 `--api-key`；子进程失败错误信息中必须对 `api_key` 脱敏（替换为 `***`）。
- 外部引擎退出码 `0` 后，必须读取 `--out` 并通过 `BenchmarkReport.from_dict(...)` 校验字段合法性；文件缺失或结构非法一律报错（退出码 `1`）。
- `infer-bench run` 无论使用哪种引擎，都在 stdout 打印统一摘要表（含 `engine` 行标明实际执行引擎）与 `report written to: <out>`。

### 7.7 v2 锁定契约
v2 新增 `EngineInfo`（位于 `src/infer_bench/schemas.py`）与锁定验收测试 `tests/acceptance/test_v2_acceptance.py`。
