# infer-bench 架构设计

本文档面向开发者与协作者，说明 `infer-bench` 的模块边界、执行链路、核心不变量与版本演进。需求细则与锁定字段定义见 [../SPEC.md](../SPEC.md) 和 [../src/infer_bench/schemas.py](../src/infer_bench/schemas.py)。

## 1. 总体架构

```mermaid
flowchart LR
    CLI["CLI 入口 (cli.py)"]

    subgraph Orchestration["调度与编排层"]
        SCEN["场景校验与提示词生成 (scenario.py)"]
        DISP["多引擎发现与子进程调度 (engines.py)"]
        SUITE["矩阵多轮编排 (suite.py)"]
        SWEEP["并发阶梯扫频 (sweep.py)"]
    end

    subgraph Engines["三套同构执行引擎"]
        PY["Python 异步引擎 (runner.py + metrics.py)"]
        RS["Rust 原生引擎 (engines/rust · infer-bench-rs)"]
        CPP["C++20 多线程引擎 (engines/cpp · infer-bench-cpp)"]
    end

    subgraph Targets["被测推理服务 / 本地靶机"]
        MOCK["本地 Mock SSE (mock_server.py / infer-bench-rs mock)"]
        REAL["真实服务 (vLLM / SGLang / Ollama / OpenAI API)"]
    end

    SCHEMA["统一契约 (schemas.py · BenchmarkReport / SuiteReport / SweepReport)"]

    subgraph Delivery["下游分析与交付层"]
        CMP["SLO 回归门禁 (compare.py)"]
        DASH["离线 HTML/SVG 战报 (dashboard.py)"]
        CI["CI 门禁导出 (ci_gate.py)"]
    end

    DATA["独立负载集与思维链工具库 (dataset.py)"]

    CLI --> SCEN
    CLI --> DISP
    CLI --> SUITE
    CLI --> SWEEP
    CLI --> CMP
    CLI --> DASH
    CLI --> CI

    SUITE --> DISP
    SUITE --> CMP
    SWEEP --> DISP
    SCEN --> PY
    SCEN --> DISP

    DISP --> PY
    DISP --> RS
    DISP --> CPP
    DISP --> MOCK

    PY --> MOCK
    PY --> REAL
    RS --> MOCK
    RS --> REAL
    CPP --> MOCK
    CPP --> REAL

    PY --> SCHEMA
    RS --> SCHEMA
    CPP --> SCHEMA
    SUITE --> SCHEMA
    SWEEP --> SCHEMA

    SCHEMA --> CMP
    SCHEMA --> DASH
    SCHEMA --> CI
    DATA -. "DatasetSample / ReasoningSplit" .-> SCHEMA
```

核心收敛点是 `src/infer_bench/schemas.py`：Python、Rust、C++20 三套执行引擎产出完全同构的 13 字段 `BenchmarkReport` JSON，使上游调度（`suite` / `sweep`）与下游门禁/可视化（`compare` / `report` / `ci-gate`）实现跨引擎无缝互操作。

## 2. 目录与模块职责

### `src/infer_bench/` 核心包

| 模块 | 职责 |
|---|---|
| `cli.py` | 统一 CLI 入口，解析全部 8 个子命令（`engines`/`mock`/`run`/`compare`/`suite`/`sweep`/`report`/`ci-gate`），强制执行退出码契约（`0`/`2`/`1`）、单行 stderr 报错与 `api_key` 脱敏 |
| `schemas.py` | 唯一共享数据契约（锁定文件）：`MockConfig`、`ScenarioConfig`、`RequestRecord`、`LatencyStats`、`BenchmarkReport`、`CompareRules`/`CompareResult`、`EngineInfo`、`Suite*`、`Sweep*`、`Dataset*`、`ReasoningSplit`、`CiGateSummary` |
| `scenario.py` | 严格校验场景 YAML（拒绝未知键、拒绝把 `bool` 当整数、校验 `extra_headers` 无 CR/LF），确定性生成正式与预热提示词（含共享前缀比例控制） |
| `mock_server.py` | 基于 `aiohttp` 的确定性本地 Mock SSE Server，支持 TTFT/ITL 模拟、前缀缓存命中加速、`fail_rate` HTTP 故障注入与 `disconnect_after_tokens` 中途断流 |
| `runner.py` | Python 异步压测参考实现：`SSEStreamDecoder` 字节级增量解码、无限连接池 + `Semaphore` 并发控制、开环 `arrival_rate_rps` 节拍、预热与错误分类 |
| `metrics.py` | 线性插值分位数（`mean`/`p50`/`p95`/`p99`/`min`/`max`）与报告聚合，执行错误隔离硬规则及 goodput 口径计算 |
| `compare.py` | 相对 SLO 回归门禁（`ttft_p95_pct`、`itl_p95_pct`、`throughput_drop_pct`、`error_rate`）；统一“正值代表变差”，缺失延迟桶时以 `+inf` fail-closed |
| `engines.py` | 多引擎发现（`discover_engine`/`discover_engines`）、fail-closed 解析（`resolve_engine`）、外部二进制子进程调度（`run_with_engine`/`serve_mock_subprocess`）与输出结构校验 |
| `suite.py` | 解析并校验 `suite.yaml`（相对路径以配置文件目录为基准），编排多引擎 × 多场景 × 多轮执行，丢弃 `warmup_rounds` 后算字段级中位数并输出 `summary.json` / `report.md` |
| `sweep.py` | 解析并升序校验 `--concurrencies`，为每个阶梯无副作用覆写 `max_concurrency` 执行压测，按绝对 SLO 阈值定位 `max_safe_concurrency` 与 `peak_safe_tok_s`（支持 `--stop-on-violation`） |
| `dashboard.py` | 自动识别 `run`/`suite`/`sweep` JSON，生成零外部网络依赖的单文件 HTML5 + 内联 SVG 战报，对全部外部文本执行 XSS HTML 转义与密钥脱敏 |
| `dataset.py` | 真实负载 JSONL 解析（OpenAI Chat / ShareGPT / 纯 prompt）、长度分桶确定性采样与思维链（`reasoning_content` / `content`）拆分工具库 |
| `ci_gate.py` | 自动识别 `compare`/`suite`/`sweep` JSON，生成严格可解析的 JUnit XML（剔除非法 XML 1.0 控制字符）与 GitHub Actions Markdown 摘要，全量脱敏 `api_key` |
| `__init__.py` | 包元信息（`__version__`） |

### 原生引擎、场景、脚本与测试

| 目录 / 文件 | 职责 |
|---|---|
| `engines/rust/` | Rust 2021 高性能引擎（`tokio` + `hyper` 1 + `hyper-rustls`），提供 `infer-bench-rs run` 与高并发 keep-alive `infer-bench-rs mock`（不支持故障注入）；内部模块与 Python 一一对应（`cli`/`scenario`/`sse`/`runner`/`metrics`/`report`/`mock`） |
| `engines/cpp/` | 零第三方下载的 C++20 + 系统 `libcurl` 引擎（`infer-bench-cpp`，仅支持 `run`）；通过 `shard.cpp` 按工作线程分片，每线程独立 `curl_multi` 事件循环与连接池以消除热路径锁竞争；`make test` 在 ASan/UBSan 下验证纯逻辑组件 |
| `scenarios/` | 内置 YAML 配置：`smoke_mock.yaml`（轻量冒烟）、`v1_high_conc.yaml` / `v1_sustained.yaml`（高并发竞技场）、`v3_real_target.yaml`（真实服务特性模板）、`v4_suite_smoke.yaml`（矩阵套件模板） |
| `scripts/` | 独立评测与红队脚本：`v1_arena.py`（高并发多轮中位数与峰值 RSS 竞技场）、`v3_chaos_arena.py`（跨引擎混沌对抗靶机与不变量校验）、`v6_e2e_redteam.py`（端到端安全/契约红队审计） |
| `tests/acceptance/` | 锁定验收测试（`test_v0_acceptance.py` 至 `test_v6_acceptance.py`，共 6 套），由 Architect 维护，约束各版本公共契约 |
| `tests/unit/` | 单元与 CLI 行为测试（14 个测试文件），覆盖各模块边界条件、畸形输入与异常路径 |

## 3. 关键设计机制

### 3.1 多引擎发现优先级与 Fail-Closed 规则

`engines.py` 按固定 4 级顺序查找原生引擎（目标必须为普通文件且具备可执行权限）：

1. **`override`**：`--engine-bin <path>`（仅允许与显式 `--engine rust` 或 `--engine cpp` 同用；与 `auto` / `python` 同用直接报 `ValueError`）。
2. **`env`**：非空环境变量 `INFER_BENCH_RUST_BIN` / `INFER_BENCH_CPP_BIN`。
3. **`workspace`**：仓库本地构建产物——Rust 依次检查 `engines/rust/target/release/infer-bench-rs` → `debug/infer-bench-rs`；C++ 检查 `engines/cpp/build/infer-bench-cpp`。
4. **`path`**：在 `PATH` 中查找 `infer-bench-rs` / `infer-bench-cpp`。

**Fail-Closed 设计原则：**
- **显式不降级**：`override` 或 `env` 指向不存在/不可执行路径时，立即返回 `available=False`（不回退到后续层级）；显式请求 `--engine rust` / `--engine cpp` 但不可用时，抛出 `EngineUnavailableError`（退出码 `1`）并打印 `build_hint`，绝不静默回退到 Python。
- **`auto` 路由策略**：`run` 按 `rust → cpp → python` 选首个可用引擎；`mock` 在无故障注入时按 `rust → python` 选择，一旦启用 `--fail-rate > 0` 或 `--disconnect-after-tokens` 则自动选择 `python`（显式 `--engine rust` 搭配故障注入参数直接 fail-closed 报错）。
- **子进程契约与脱敏**：调度原生引擎前先在 Python 侧校验场景 YAML；`api_key` 为空时不传递 `--api-key`，出错信息一律将密钥替换为 `***`；外部进程退出码 `0` 后，必须读取 `--out` 并通过 `BenchmarkReport.from_dict(...)` 校验字段完整合法。

### 3.2 流式 SSE 解析与错误隔离

Python（`runner.py`）、Rust（`sse.rs` / `runner.rs`）与 C++20（`sse.cpp` / `runner.cpp`）三套引擎共同遵守同一套测量与解析不变量，并由 `scripts/v3_chaos_arena.py` 跨引擎对抗验证：

- **字节级增量解码**：TCP 块可能把多字节 UTF-8 字符（如中文/Emoji）从中间截断，也可能把多帧粘连在同一包内。三套引擎都在原始字节缓冲区上按 `0x0A`（`\n`）切出完整行后再解码 UTF-8，忽略空行、`:` 注释行与非 `data:` 字段；EOF 时未以 `\n` 终止的残留字节绝不吐出，强制归类为 `incomplete_stream`。
- **HTTP 非 2xx 优先**：响应状态码不在 `[200, 300)` 内时立即归类为 `http_<status>`（如 `http_429`、`http_503`），不继续按 SSE 解析响应体，避免错误页中偶发文本或非法 JSON 被误判为成功或 `invalid_json`。
- **错误隔离与 goodput**：`http_<status>`、`timeout`、`incomplete_stream`、`invalid_json`、`invalid_payload`、`client_error` 均标记 `ok=False`，只进入 `failed_requests`、`error_rate` 与 `errors`，绝不进入 `ttft_ms` / `itl_ms` / `e2e_ms` 分位数；`rps` 与 `output_tokens_per_sec` 仅统计成功请求与成功输出 token。
- **`include_usage` 优先**：开启 `include_usage: true` 后，请求体附带 `"stream_options": {"include_usage": true}`。流内若出现非 `null` 的 `usage` 必须为对象且 `usage.completion_tokens` 为非负整数（拒绝 `bool`/浮点/负数/字符串，否则记为 `invalid_payload`）；仅当流以 `data: [DONE]` 正常结束且观测到合法 `usage.completion_tokens` 时取最后一个合法值作为 `output_tokens`，否则回退为有效 `delta.content` chunk 数。纯 `usage` / 空 `choices` 尾帧不触发 TTFT/ITL 计时。
- **`warmup_requests` 彻底隔离**：预热请求在正式计时起点 `started` 之前按相同并发上限、超时、自定义头（`--api-key` 优先覆盖任意大小写的 `Authorization`）与 `include_usage` 执行完毕，所有延迟与错误完全丢弃，不计入任何正式统计。

### 3.3 `dataset.py`（V6B）现状与库调用方式

`src/infer_bench/dataset.py` 当前作为 **Python 库模块**提供，**尚未挂接至 CLI 子命令**。它补齐真实业务负载准备与推理模型流式拆包能力：

- **多格式 JSONL 加载**：`load_jsonl_dataset` 同时兼容 OpenAI Chat（`messages`，支持纯文本与多模态 `text` 块拼接）、ShareGPT（`conversations` 含 `system`/`human`/`user`）与纯 `prompt` JSONL；默认遇畸形行抛带行号 `ValueError`，可设 `skip_invalid=True` 跳过，但有效样本为 `0` 时强制 fail-closed。
- **分桶与确定性采样**：`classify_length_bucket` 按字符数划分为 `short`（`<=256`）/ `medium`（`<=1024`）/ `long`；`sample_dataset` 使用局部 `random.Random(seed)` 可复现采样（不污染全局随机状态），样本不足时确定性循环补齐，并按 `shared_prefix_ratio` 注入 `shared_prefix`（不原地修改输入对象）。
- **思维链拆分**：`extract_reasoning_split` 从 OpenAI 兼容 SSE chunk 序列中分离 `delta.reasoning_content`（兜底 `delta.reasoning`）与 `delta.content`，对空 `choices` / `usage` 尾帧安全容错。

```python
from infer_bench.dataset import (
    extract_reasoning_split,
    load_jsonl_dataset,
    sample_dataset,
)

# 1. 加载真实 JSONL 数据集并查看长度分桶统计
samples, summary = load_jsonl_dataset("prompts.jsonl", skip_invalid=True)

# 2. 按桶确定性采样 16 条，50% 注入共享系统前缀以测试 prefix cache
batch = sample_dataset(
    samples,
    count=16,
    seed=42,
    bucket="medium",
    shared_prefix_ratio=0.5,
    shared_prefix="You are a concise assistant.\n",
)

# 3. 拆分推理模型流式 chunk 中的思维链与最终正文
chunks = [
    {"choices": [{"delta": {"reasoning_content": "step 1"}}]},
    {"choices": [{"delta": {"content": "42"}}]},
    {"choices": [], "usage": {"completion_tokens": 2}},
]
split = extract_reasoning_split(chunks)
# split.reasoning_text == "step 1", split.content_text == "42"
```

## 4. 版本演进速览（v0 → v6）

| 版本 | 核心能力 | 对应验收 marker / 验证入口 |
|---|---|---|
| `v0` | 本地 Mock SSE 靶机、YAML 场景压测器、分位数统计与 `compare` 相对 SLO 回归门禁 | `t01`, `t02`, `t03` |
| `v1` | 高并发客户端性能盲赛：Python 移除连接池暗上限与 goodput 修正、Rust 引擎及高速 Mock、C++20 多线程 `curl_multi` 引擎 | `tests/unit/test_v1_python_opt.py`、`scripts/v1_arena.py` |
| `v2` | `engines.py` 多引擎 4 级发现与 fail-closed 调度，统一 `infer-bench engines` 及 `--engine` / `--engine-bin` CLI | `v2a`, `v2b` |
| `v3` | 三引擎真实推理服务适配（`warmup_requests`、`include_usage`、`extra_headers`、非 2xx 优先）与 `v3_chaos_arena.py` 混沌红队 | `v3_py`, `v3_rust`, `v3_cpp`, `v3_chaos` |
| `v4` | `infer-bench suite` 多引擎 × 多场景 × 多轮中位数矩阵压测与 `summary.json` / `report.md` 流水线 | `v4_suite` |
| `v5` | `infer-bench sweep` 并发阶梯扫频、绝对 SLO 容量拐点寻优（`max_safe_concurrency` / `peak_safe_tok_s`）与提前中止 | `v5_sweep` |
| `v6` | 三线并行交付：离线单文件 HTML/SVG 战报（`report`）、JSONL 数据集与思维链拆分（`dataset.py`）、CI 门禁导出（`ci-gate`）与 `v6_e2e_redteam.py` | `v6_dashboard`, `v6_dataset`, `v6_ci_gate` |
