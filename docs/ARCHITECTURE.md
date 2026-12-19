# infer-bench 架构设计

本文档面向开发者与协作者，说明 `infer-bench` 的模块边界、执行链路、核心不变量与版本演进。需求细则与锁定字段定义见 [../SPEC.md](../SPEC.md) 和 [../src/infer_bench/schemas.py](../src/infer_bench/schemas.py)。

## 1. 总体架构

```mermaid
flowchart LR
    CLI["CLI 入口 (cli.py)"]

    subgraph Orchestration["调度与编排层"]
        SCEN["场景校验与提示词生成 (scenario.py)"]
        PROF["本地安全 Profile 管理 (profiles.py)"]
        DISP["多引擎发现与子进程调度 (engines.py)"]
        SUITE["矩阵多轮编排 (suite.py)"]
        SWEEP["并发阶梯扫频 (sweep.py)"]
        LAD["阶梯 Trace 采集与 A/B (ladder_runner.py)"]
        DATA["真实负载集与思维链拆分 (dataset.py)"]
    end

    subgraph Engines["执行引擎与真实目标 Trace"]
        PY["Python 异步引擎 (runner.py + metrics.py)"]
        RS["Rust 原生引擎 (engines/rust · infer-bench-rs)"]
        CPP["C++20 多线程引擎 (engines/cpp · infer-bench-cpp)"]
        REAL_ENG["真实目标探活与 Trace 引擎 (real_target.py)"]
    end

    subgraph Targets["被测推理服务 / 模拟器"]
        MOCK["本地 Mock SSE (mock_server.py / infer-bench-rs mock)"]
        REAL["真实服务 (llama-server / vLLM / SGLang / Ollama / 云端 API)"]
        LLMSIM["llm_server 无头回放模拟器 (replay.ts)"]
    end

    SCHEMA["统一契约 (schemas.py · BenchmarkReport / BenchmarkTrace / ParityReport)"]

    subgraph Delivery["下游分析与交付层"]
        CMP["SLO 回归门禁 (compare.py)"]
        SIMB["Real-vs-Sim 对账桥 (sim_bridge.py)"]
        CAL["Cost Model 校准器 (calibrator.py)"]
        DASH["离线 HTML/SVG 战报 (dashboard.py)"]
        PDASH["Parity 离线战报 (parity_dashboard.py)"]
        CDASH["Calibration 离线战报 (calibration_dashboard.py)"]
        CI["CI 门禁导出 (ci_gate.py)"]
    end

    CLI --> SCEN
    CLI --> PROF
    CLI --> DISP
    CLI --> SUITE
    CLI --> SWEEP
    CLI --> LAD
    CLI --> REAL_ENG
    CLI --> CMP
    CLI --> SIMB
    CLI --> CAL
    CLI --> DASH
    CLI --> PDASH
    CLI --> CDASH
    CLI --> CI

    DATA --> REAL_ENG
    PROF --> REAL_ENG
    PROF --> DISP
    LAD --> REAL_ENG
    SUITE --> DISP
    SUITE --> CMP
    SWEEP --> DISP
    SCEN --> PY
    SCEN --> DISP
    SCEN --> REAL_ENG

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
    REAL_ENG --> REAL
    SIMB --> LLMSIM
    CAL --> SIMB

    PY --> SCHEMA
    RS --> SCHEMA
    CPP --> SCHEMA
    REAL_ENG --> SCHEMA
    LAD --> SCHEMA
    SUITE --> SCHEMA
    SWEEP --> SCHEMA
    SIMB --> SCHEMA
    CAL --> SCHEMA

    SCHEMA --> CMP
    SCHEMA --> SIMB
    SCHEMA --> CAL
    SCHEMA --> DASH
    SCHEMA --> PDASH
    SCHEMA --> CDASH
    SCHEMA --> CI
```

核心收敛点是 `src/infer_bench/schemas.py`：Python、Rust、C++20 三套执行引擎产出完全同构的 13 字段 `BenchmarkReport` JSON，使上游调度（`suite` / `sweep`）与下游门禁/可视化（`compare` / `report` / `ci-gate`）实现跨引擎无缝互操作；真实服务压测则通过 `real_target.py` 产出逐请求 `BenchmarkTrace`，经 `sim_bridge.py` 驱动 `llm_server` 回放后收敛至 `ParityReport` 供对账与战报消费。

## 2. 目录与模块职责

### `src/infer_bench/` 核心包

| 模块 | 职责 |
|---|---|
| `cli.py` | 统一 CLI 入口，解析全部 15 个子命令（`engines`/`mock`/`profile`/`probe`/`run`/`compare`/`suite`/`sweep`/`ladder`/`prefix-ab`/`parity`/`parity-ladder`/`calibrate`/`report`/`ci-gate`）及 `--version`/`-V`，强制执行退出码契约（`0`/`2`/`1`）、单行 stderr 报错与 `api_key` 脱敏 |
| `_redaction.py` | 共享密钥脱敏模块：提供原文、JSON 转义与 HTML 转义文本/结构化值脱敏，覆盖 CLI、报告、Trace、战报与 CI 门禁 |
| `schemas.py` | 唯一共享数据契约（锁定文件）：`MockConfig`、`ScenarioConfig`、`RequestRecord`、`LatencyStats`、`BenchmarkReport`、`CompareRules`/`CompareResult`、`EngineInfo`、`Suite*`、`Sweep*`、`Dataset*`、`ReasoningSplit`、`CiGateSummary`，V7 的 `TargetInfo`、`TraceProvenance`、`RequestTraceRecord`、`BenchmarkTrace`、`ParityMetricDelta`、`SimSummarySnapshot`、`ParityRules`、`ParityStepComparison`、`ParityReport`，以及 V8 的 `LadderStepEntry`、`LadderManifest`、`PrefixCacheComparison`、`CalibrationParamChange`、`CalibrationMetricScore`、`CalibrationReport` |
| `profiles.py` | 管理本机受保护的目标连接配置（`~/.config/infer-bench/profiles.yaml`，权限 `0600`），支持 `--profile` 与 `--api-key-env` 密钥环境变量解析及错误脱敏 |
| `scenario.py` | 严格校验场景 YAML（拒绝未知键、拒绝把 `bool` 当整数、校验 `extra_headers` 无 CR/LF），确定性生成正式与预热提示词（含共享前缀比例控制） |
| `mock_server.py` | 基于 `aiohttp` 的确定性本地 Mock SSE Server，支持 TTFT/ITL 模拟、前缀缓存命中加速、`fail_rate` HTTP 故障注入与 `disconnect_after_tokens` 中途断流 |
| `runner.py` | Python 异步压测参考实现：`SSEStreamDecoder` 字节级增量解码、无限连接池 + `Semaphore` 并发控制、开环 `arrival_rate_rps` 节拍、预热与错误分类 |
| `real_target.py` | 真实目标接入与 Trace 引擎：规范化 OpenAI 基址（`resolve_openai_endpoint`）、`/models`+`/health`+`/slots` 探活（`probe_target`）、本机 `llama-server` 生命周期托管（校验端口 `1..65535` 与控制字符，已通过 `--llama-model` 接入 `ladder`/`prefix-ab`）与 SHA-256 溯源、`DatasetSample` 直通、思维链 `ttft_mode` 双口径计时与逐请求 `BenchmarkTrace` 采集 |
| `metrics.py` | 线性插值分位数（`mean`/`p50`/`p95`/`p99`/`min`/`max`）与报告聚合，执行错误隔离硬规则及 goodput 口径计算 |
| `compare.py` | 相对 SLO 回归门禁（`ttft_p95_pct`、`itl_p95_pct`、`throughput_drop_pct`、`error_rate`）；统一“正值代表变差”，缺失延迟桶时以 `+inf` fail-closed |
| `engines.py` | 多引擎发现（`discover_engine`/`discover_engines`）、fail-closed 解析（`resolve_engine`）、外部二进制子进程调度（`run_with_engine`/`serve_mock_subprocess`）与输出结构校验 |
| `suite.py` | 解析并校验 `suite.yaml`（相对路径以配置文件目录为基准），编排多引擎 × 多场景 × 多轮执行，丢弃 `warmup_rounds` 后算字段级中位数并输出 `summary.json` / `report.md` |
| `sweep.py` | 解析并升序校验 `--concurrencies`，为每个阶梯无副作用覆写 `max_concurrency` 执行压测，按绝对 SLO 阈值定位 `max_safe_concurrency` 与 `peak_safe_tok_s`（支持 `--stop-on-violation`） |
| `sim_bridge.py` | `llm_server` 无头回放桥：将实测 `BenchmarkTrace`（fail-closed 校验正整数 token 数）映射为 `RequestSpec` 驱动模拟回放，支持 `cost_overrides` 覆写并保持 `simulated=true` 与 `+override` 诚实标注，计算单次与并发阶梯 Real vs Sim `ParityReport` 并写出 `parity.json` / `parity.md` |
| `ladder_runner.py` | V8A 一键并发阶梯采集与前缀缓存 A/B 对照：`parse_ladder_concurrencies`、`LadderManifest` 读写与 `load_ladder_traces`、`run_concurrency_ladder`（已接入 `infer-bench ladder` / `parity-ladder`）、`run_prefix_cache_ab`（已接入 `infer-bench prefix-ab`），全程脱敏 `api_key` |
| `calibrator.py` | V8B 留出隔离 Cost Model 校准器：`split_fit_holdout_concurrencies`、`score_parity_report`、`calibrate_cost_model`（阶段 2 只评估 Fit 集、阶段 3 冻结后才评估 Holdout）、`render_ts_cost_profile_snippet`、`render_calibration_markdown`、`write_calibration_artifacts` |
| `dashboard.py` | 自动识别 `run`/`suite`/`sweep` JSON 并支持 `prefix_cache_ab.json`（`detect_prefix_ab_report`/`write_prefix_ab_html`），生成零外部网络依赖的单文件 HTML5 + 内联 SVG 战报，对全部外部文本执行 XSS HTML 转义与密钥脱敏 |
| `parity_dashboard.py` | 渲染 Real vs Sim（`single` / `ladder`）零外链单文件 HTML5 + 内联 SVG 战报，强制区分 `MEASURED` 与 `SIMULATED` 徽章并可选叠加 `BenchmarkTrace` 思维链与缓存命中统计 |
| `calibration_dashboard.py` | V8C 校准前后离线 HTML/SVG 战报：`detect_calibration_report`、`load_calibration_report`、`render_calibration_html`、`write_calibration_html`，展示 `MEASURED`/`SIMULATED`/`Before`/`After`/`Fit`/`Holdout` 三曲线与误差收敛图，全程 XSS 转义与密钥脱敏 |
| `dataset.py` | 真实负载 JSONL 解析（OpenAI Chat / ShareGPT / 纯 prompt）、长度分桶确定性采样与思维链（`reasoning_content` / `content`）拆分工具库（已通过 `run --dataset` 接入 CLI） |
| `ci_gate.py` | 自动识别 `compare`/`suite`/`sweep`/`parity`/`calibration` JSON，生成严格可解析的 JUnit XML（剔除非法 XML 1.0 控制字符）与 GitHub Actions Markdown 摘要，全量脱敏 `api_key` |
| `__init__.py` | 包元信息（`__version__`） |

### 原生引擎、场景、脚本与测试

| 目录 / 文件 | 职责 |
|---|---|
| `engines/rust/` | Rust 2021 高性能引擎（`tokio` + `hyper` 1 + `hyper-rustls`），提供 `infer-bench-rs run` 与高并发 keep-alive `infer-bench-rs mock`（不支持故障注入）；内部模块与 Python 一一对应（`cli`/`scenario`/`sse`/`runner`/`metrics`/`report`/`mock`） |
| `engines/cpp/` | 零第三方下载的 C++20 + 系统 `libcurl` 引擎（`infer-bench-cpp`，仅支持 `run`）；通过 `shard.cpp` 按工作线程分片，每线程独立 `curl_multi` 事件循环与连接池以消除热路径锁竞争；`make test` 在 ASan/UBSan 下验证纯逻辑组件 |
| `scenarios/` | 内置 YAML 与负载集：`smoke_mock.yaml`（轻量冒烟）、`v1_high_conc.yaml` / `v1_sustained.yaml`（高并发竞技场）、`v3_real_target.yaml`（真实服务特性模板）、`v4_suite_smoke.yaml`（矩阵套件模板）、`v7_llama_qwen05b.yaml`（本机 `llama-server` 场景模板）及 `prompts_sample.jsonl` |
| `scripts/` | 独立评测与红队脚本：`v1_arena.py`（高并发多轮中位数与峰值 RSS 竞技场）、`v3_chaos_arena.py`（跨引擎混沌对抗靶机与不变量校验）、`v6_e2e_redteam.py`（端到端安全/契约红队审计）、`v7_sim_parity_audit.py`（Real-vs-Sim 契约与脱敏不变量审计）、`v8_calibration_audit.py`（Cost Model 校准留出隔离与脱敏审计） |
| `tests/acceptance/` | 锁定验收测试（`test_v0_acceptance.py` 至 `test_v8_acceptance.py`，共 8 套），由 Architect 维护，约束各版本公共契约 |
| `tests/unit/` | 单元与 CLI 行为测试（28 个测试文件），覆盖各模块边界条件、畸形输入、安全脱敏、三引擎加固与异常路径 |
| `.github/workflows/ci.yml` | GitHub Actions CI 工作流（Node 24 原生 Actions）：串行验证 Rust release 构建与测试、C++20 `clang++` 构建与测试、`ruff`、全量 `pytest` 及 4 套交叉引擎/红队审计脚本 |
| `.github/workflows/release.yml` | 多平台 Release 工作流（`v*` tag 触发）：构建并冒烟验证 Python wheel/sdist 与 `linux-x86_64` / `macos-arm64` 原生引擎归档，自动生成 `SHA256SUMS.txt` 并发布 GitHub Release |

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

### 3.3 `dataset.py`（V6B）CLI 接入与库调用方式

`src/infer_bench/dataset.py` 已通过 `infer-bench run --dataset`（经由 `real_target.py`）接入主 CLI，同时仍可作为独立 Python 库使用，补齐真实业务负载准备与推理模型流式拆包能力：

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

### 3.4 真实目标、Real-vs-Sim 对账与本地 Profile（V7 + Profiles）

- **OpenAI 兼容基址规范化与双口径 TTFT**：`real_target.py` 通过 `resolve_openai_endpoint` 自动识别已含 `/v1` 后缀的网关地址（如 `https://opencode.ai/zen/go/v1`），避免拼接出 `/v1/v1/...`；默认 `ttft_mode="first_non_empty"` 将首个非空 `reasoning_content`/`reasoning`/`content` 计为 `ttft_ms` 并单独记录 `first_content_ms`（可显式切换 `content_only`）。
- **诚实标签与 Fail-Closed 回放对账**：`sim_bridge.py` 强制实测与模拟完全隔离——仅接受带有完整正整数 `prompt_tokens`/`output_tokens` 的成功请求（绝不猜测 token 数），并要求 `llm_server` 回放 JSON 显式返回 `simulated === true` 与非空 `costModelVersion`；`parity.json` 同时可由 `infer-bench report` 渲染为对比战报，并由 `infer-bench ci-gate` 导出 JUnit XML / GitHub Summary。
- **受保护本地 Profile（`0600`）**：`profiles.py` 将多目标连接配置保存在 `~/.config/infer-bench/profiles.yaml`（目录 `0700`、文件 `0600`），优先推荐使用 `--api-key-env <VAR>` 间接引用密钥，避免命令行参数或配置持久化明文凭证，所有错误与报告输出自动执行密钥脱敏。
- **V8 真机-模拟闭环校准**：`ladder_runner.py` 一键采集多并发阶梯 Trace 与 Prefix Cache A/B 对照；`calibrator.py` 严格在 Fit 并发集上优化参数、冻结后才在 Holdout 并发集上做独立验证（零留出泄露），并输出可直接合入 `llm_server` 的 TypeScript Profile 片段；`calibration_dashboard.py` 渲染 Before/After 三曲线收敛战报，`parity-ladder` / `calibrate` / `report` 已全部接入 `cli.py`。

## 4. 版本演进速览（v0 → v8）

| 版本 | 核心能力 | 对应验收 marker / 验证入口 |
|---|---|---|
| `v0` | 本地 Mock SSE 靶机、YAML 场景压测器、分位数统计与 `compare` 相对 SLO 回归门禁 | `t01`, `t02`, `t03` |
| `v1` | 高并发客户端性能盲赛：Python 移除连接池暗上限与 goodput 修正、Rust 引擎及高速 Mock、C++20 多线程 `curl_multi` 引擎 | `tests/unit/test_v1_python_opt.py`、`scripts/v1_arena.py` |
| `v2` | `engines.py` 多引擎 4 级发现与 fail-closed 调度，统一 `infer-bench engines` 及 `--engine` / `--engine-bin` CLI | `v2a`, `v2b` |
| `v3` | 三引擎真实推理服务适配（`warmup_requests`、`include_usage`、`extra_headers`、非 2xx 优先）与 `v3_chaos_arena.py` 混沌红队 | `v3_py`, `v3_rust`, `v3_cpp`, `v3_chaos` |
| `v4` | `infer-bench suite` 多引擎 × 多场景 × 多轮中位数矩阵压测与 `summary.json` / `report.md` 流水线 | `v4_suite` |
| `v5` | `infer-bench sweep` 并发阶梯扫频、绝对 SLO 容量拐点寻优（`max_safe_concurrency` / `peak_safe_tok_s`）与提前中止 | `v5_sweep` |
| `v6` | 三线并行交付：离线单文件 HTML/SVG 战报（`report`）、JSONL 数据集与思维链拆分（`dataset.py`）、CI 门禁导出（`ci-gate`）与 `v6_e2e_redteam.py` | `v6_dashboard`, `v6_dataset`, `v6_ci_gate` |
| `v7` + `profiles` | 真实模型探活与 `llama-server` 托管（`probe` / `run --trace-out`）、`llm_server` 无头回放对账（`parity`）、Real-vs-Sim 离线战报（`parity_dashboard.py`）、`v7_sim_parity_audit.py` 及 `0600` 本地目标配置（`profile`） | `v7_real_target`, `v7_sim_bridge`, `v7_parity_dashboard`、`tests/unit/test_profiles.py` |
| `v8` | 真机-模拟闭环校准与一键阶梯对账：`ladder_runner.py`（阶梯采集与 Prefix Cache A/B）、`calibrator.py`（留出隔离 Cost Model 拟合）与 `v8_calibration_audit.py`、`calibration_dashboard.py`（Before/After 离线战报）、`ladder` / `parity-ladder` / `calibrate` / `report` 路由 | `v8_ladder`, `v8_calibrator`, `v8_dashboard` |
| `hardening`（`v0.1.0`） | Phase 1–3 安全、三引擎与 CLI/CI 加固：结构化/HTML 脱敏、`0600` 原子写、有限数 fail-closed 门禁、三引擎统一 `SplitMix64` PRNG 与 4 MiB SSE 行缓冲上限、`compare --json-out`、`--version`、GitHub Actions CI | `tests/unit/test_phase1_hardening.py`、`test_phase2_hardening.py`、`test_phase3_hardening.py` |
| `v0.2.0` | 暴露 `prefix-ab` CLI 子命令、新增 `linux-x86_64` / `macos-arm64` 多平台原生引擎 Release 流水线、升级 CI Actions 至 Node 24 原生版本 | `tests/unit/test_v8_cli.py`、`.github/workflows/release.yml` |
| `v0.3.0` | 补齐下游闭环：`report` 与 `prefix-ab --html-out` 支持 `prefix_cache_ab.json` 离线 HTML/SVG 战报，`ci-gate` 支持 `calibration.json` JUnit XML 与 GitHub Summary 导出 | `tests/unit/test_v9_downstream_closure.py` |
| `v0.4.0` | 本机 `llama-server` 一键托管 CLI：`ladder` 与 `prefix-ab` 新增 `--llama-model` 等托管参数、GGUF SHA-256 溯源输出及退出回收，并加固端口范围与控制字符校验 | `tests/unit/test_v10_managed_llama_cli.py` |
