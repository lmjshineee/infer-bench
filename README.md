# infer-bench

面向 OpenAI-compatible 流式推理接口 `POST /v1/chat/completions`（`stream=true`）的本地压测、多引擎对比、SLO 回归门禁与容量寻优工具。内置确定性本地 Mock SSE 靶机，无需 GPU 即可走通压测、并发扫频、离线 HTML/SVG 战报与 CI 门禁全闭环，也可直接对接 vLLM、SGLang、Ollama 及云端 OpenAI 兼容服务。

## 核心指标与门禁约定

| 项 | 定义 / 规则 |
|---|---|
| `TTFT` | 发出请求至收到首个非空 `choices[0].delta.content` token chunk 的耗时（ms） |
| `ITL` | 单请求内相邻两个有效 token chunk 的时间间隔（ms），汇总时展平所有成功请求样本算分位数 |
| `E2E` | 发出请求至收到 `data: [DONE]` 终止帧的总耗时（ms） |
| 吞吐（goodput） | `rps = completed_requests / duration_s`、`output_tokens_per_sec = total_output_tokens / duration_s`；开启 `include_usage` 时优先采用 `usage.completion_tokens` |
| 错误隔离硬规则 | 非 `2xx`、超时、断流（未收到 `[DONE]`）、非法 JSON / 畸形帧均记为 `ok=False`，只计入 `failed_requests`、`error_rate` 与 `errors`，绝不污染 `ttft_ms` / `itl_ms` / `e2e_ms` 分位数 |
| 退出码 `0` | 执行成功；门禁类命令（`compare` / `suite` / `sweep` / `parity` / `parity-ladder` / `calibrate` / `ci-gate`）满足全部 SLO / 校准 / 对账条件 |
| 退出码 `2` | 门禁失败（`compare` 回归超限、`suite` 存在单元失败或回归、`sweep` 无安全并发阶梯、`parity`/`parity-ladder`/`calibrate` 偏差超限、`ci-gate` 判定 `passed=False`）；相关产物仍会写出 |
| 退出码 `1` | 参数错误、配置/文件非法、显式指定引擎不可用、输出目录不可写等运行时错误（单行 stderr 报错，不输出 traceback） |

## 环境准备与引擎检查

要求 Python `>= 3.12` 与 `uv`。

```bash
uv sync
uv run infer-bench engines
```

> 离线环境或已同步虚拟环境时，可将 `uv run` 替换为 `uv run --no-sync`。

Python 引擎随包内置、开箱即用；如需启用 Rust / C++20 高并发原生引擎，按需构建后再次执行 `uv run infer-bench engines` 验证：

```bash
# 可选：构建 Rust 引擎（支持 run 与高速 mock，需 Rust >= 1.82）
cargo build --release --manifest-path engines/rust/Cargo.toml

# 可选：构建 C++20 引擎（支持 run，需 clang++/g++ 与 libcurl）
make -C engines/cpp
make -C engines/cpp test   # 运行 ASan/UBSan 单元测试
```

> 也可以直接从 GitHub Releases 下载预编译原生引擎包 `infer-bench-native-<linux-x86_64|macos-arm64>.tar.gz`，解压后将二进制放入 `PATH` 或通过环境变量 `INFER_BENCH_RUST_BIN` / `INFER_BENCH_CPP_BIN` 指定。

基础代码与测试自检（完整 CI 矩阵见 [`.github/workflows/ci.yml`](.github/workflows/ci.yml)）：

```bash
uv run ruff check .
uv run pytest
```

## 3 分钟无 GPU 本地闭环体验

产物默认写入已 `.gitignore` 的 `reports/demo/`，复制即可顺序执行。

1. **检查可用引擎**

```bash
uv run infer-bench engines
```

2. **启动本地 Mock SSE 靶机（终端 1 保持运行）**

```bash
uv run infer-bench mock --port 8080 --ttft-ms 80 --itl-ms 20 --output-tokens 8
```

3. **执行基线与候选压测（终端 2）**

```bash
uv run infer-bench run \
  --scenario scenarios/smoke_mock.yaml \
  --target http://127.0.0.1:8080 \
  --out reports/demo/baseline.json

uv run infer-bench run \
  --scenario scenarios/smoke_mock.yaml \
  --target http://127.0.0.1:8080 \
  --engine auto \
  --out reports/demo/candidate.json
```

4. **SLO 回归门禁对比**

```bash
uv run infer-bench compare reports/demo/baseline.json reports/demo/candidate.json
```

> 体验故障拦截：将终端 1 靶机重启为 `uv run infer-bench mock --port 8080 --ttft-ms 180 --fail-rate 0.2`，重跑 `candidate.json` 后再次执行 `compare`，将输出超限明细并返回退出码 `2`。

5. **并发阶梯扫频与容量拐点寻优**

```bash
uv run infer-bench sweep \
  --scenario scenarios/smoke_mock.yaml \
  --target http://127.0.0.1:8080 \
  --concurrencies 1,2,4,8 \
  --max-ttft-p95-ms 200 \
  --max-itl-p95-ms 50 \
  --max-error-rate 0.01 \
  --out-dir reports/demo/sweep
```

6. **生成并打开离线 HTML/SVG 战报**

```bash
uv run infer-bench report \
  --input reports/demo/sweep/summary.json \
  --out reports/demo/sweep/dashboard.html \
  --title "Local Mock Sweep"
open reports/demo/sweep/dashboard.html   # Linux 可用 xdg-open
```

7. **矩阵套件压测与 CI 门禁导出**

```bash
uv run infer-bench suite \
  --config scenarios/v4_suite_smoke.yaml \
  --target http://127.0.0.1:8080 \
  --out-dir reports/demo/suite

uv run infer-bench ci-gate \
  --input reports/demo/suite/summary.json \
  --junit-out reports/demo/suite/junit.xml \
  --markdown-out reports/demo/suite/github-summary.md
```

## CLI 子命令速查

全局选项：`infer-bench --version` / `-V` 查看当前版本。共提供 15 个子命令：

| 子命令 | 用途 | 关键参数 | 退出码 |
|---|---|---|---|
| `engines` | 查看 `python` / `rust` / `cpp` 可用状态、模式与路径 | `[--json]` | `0` / `1` |
| `mock` | 启动确定性本地 Mock SSE 服务端（支持前缀缓存与故障注入） | `[--host] [--port] [--ttft-ms] [--itl-ms] [--output-tokens] [--prefix-factor] [--fail-rate] [--disconnect-after-tokens] [--engine python\|rust\|auto] [--engine-bin]` | `0` / `1` |
| `profile` | 管理本机受保护的目标连接配置（`~/.config/infer-bench/profiles.yaml`，权限 `0600`） | `set <name> --target [--api-key\|--api-key-env\|--no-api-key] [--header]` / `list [--json]` / `delete <name>` | `0` / `1` |
| `probe` | 探测真实 OpenAI 兼容或 `llama-server` 目标（`/v1/models` + 可选 `/health`、`/slots`） | `[--profile] [--target] [--api-key\|--api-key-env] [--timeout] [--header "K: V"] [--json]` | `0` / `1` |
| `run` | 按 YAML 场景压测目标服务并写出 `BenchmarkReport` JSON（支持真实 JSONL 数据集与逐请求 Trace） | `--scenario [--profile] [--target] --out [--api-key\|--api-key-env] [--engine] [--dataset] [--trace-out] [--temperature] [--cache-prompt\|--no-cache-prompt]` | `0` / `1` |
| `compare` | 对比基线与候选 JSON 报告并做相对 SLO 回归门禁（可导出供 `ci-gate` 消费的 JSON） | `baseline candidate [--max-ttft-p95-pct] [--max-itl-p95-pct] [--max-throughput-drop-pct] [--max-error-rate] [--json-out]` | `0` / `2` / `1` |
| `suite` | 按 YAML 矩阵编排多引擎 × 多场景 × 多轮中位数与可选基线门禁，输出 `summary.json` 与 `report.md` | `--config --out-dir [--profile] [--target] [--api-key\|--api-key-env]` | `0` / `2` / `1` |
| `sweep` | 按递增并发阶梯压测，评估绝对 SLO 上限并定位 `max_safe_concurrency` 与 `peak_safe_tok_s` | `--scenario --concurrencies --out-dir [--engine] [--engine-bin] [--profile] [--target] [--api-key\|--api-key-env] [--max-ttft-p95-ms] [--max-itl-p95-ms] [--max-e2e-p95-ms] [--max-error-rate] [--stop-on-violation]` | `0` / `2` / `1` |
| `ladder` | 按并发阶梯采集真实逐请求 `BenchmarkTrace`，落盘 `manifest.json` 供 `parity-ladder` / `calibrate` 消费 | `--scenario --concurrencies --out-dir ([--profile] [--target] \| --llama-model [--llama-bin] [--llama-port] ...) [--api-key\|--api-key-env] [--dataset] [--temperature] [--cache-prompt\|--no-cache-prompt] [--ttft-mode]` | `0` / `1` |
| `prefix-ab` | 在相同负载下成对执行 `cache_prompt=false`/`true` 实测，量化前缀缓存 TTFT 加速与命中率 | `--scenario --out-dir ([--profile] [--target] \| --llama-model [--llama-bin] [--llama-port] ...) [--api-key\|--api-key-env] [--dataset] [--temperature] [--ttft-mode] [--html-out] [--json]` | `0` / `1` |
| `parity` | 将真实压测 Trace 喂给 `llm_server` 无头模拟器回放，生成 Real vs Sim 对账报告与可选 HTML 战报 | `(--trace \| --step c=trace.json...) --llm-server-dir --out-dir [--profile] [--max-batch] [--html-out] [--max-*-err-pct]` | `0` / `2` / `1` |
| `parity-ladder` | 直接读取 V8 阶梯 `manifest.json`，一键完成全档回放、Real vs Sim 对账与可选 HTML 战报 | `--manifest --llm-server-dir --out-dir [--profile] [--max-batch] [--html-out] [--max-*-err-pct]` | `0` / `2` / `1` |
| `calibrate` | 基于实测阶梯 `manifest.json` 进行留出隔离 Cost Model 校准，产出 `calibration.json`/`calibration.md`/TS Profile 片段与可选 HTML 战报 | `--manifest --llm-server-dir --out-dir (--base-cost \| --base-cost-json) [--base-profile] [--holdout] [--max-evaluations] [--html-out] [--api-key]` | `0` / `2` / `1` |
| `report` | 将 `run` / `suite` / `sweep` / `prefix-ab` / `parity` / `calibration` JSON 渲染为零外链单文件 HTML5 + 内联 SVG 战报 | `--input --out [--trace] [--title] [--api-key]` | `0` / `1` |
| `ci-gate` | 解析 `compare` / `suite` / `sweep` / `parity` / `calibration` JSON，导出 JUnit XML 与 GitHub Actions Markdown 摘要 | `--input [--junit-out] [--markdown-out] [--api-key] [--json]` | `0` / `2` / `1` |

> 说明：`parity` / `parity-ladder` / `calibrate` 需通过 `--llm-server-dir` 指向本机 `llm_server` 仓库；其余 12 个子命令均零外部仓库依赖，可独立交付运行。

### 内置压测与红队脚本

| 脚本 | 用途 | 常用命令 |
|---|---|---|
| `scripts/v1_arena.py` | 多轮中位数高并发竞技场（macOS 下自动采集峰值 RSS） | `uv run python scripts/v1_arena.py --label rust --rounds 3 --scenario scenarios/v1_high_conc.yaml engines/rust/target/release/infer-bench-rs` |
| `scripts/v3_chaos_arena.py` | 跨引擎混沌对抗测试（UTF-8 拆包粘包、429/503 风暴、中途断流/畸形帧、预热与自定义头） | `uv run python scripts/v3_chaos_arena.py --engines python,rust,cpp` |
| `scripts/v6_e2e_redteam.py` | 端到端安全与契约红队审计（密钥防泄漏、恶意配置拦截、sweep 拐点契约、CI 门禁回环） | `uv run python scripts/v6_e2e_redteam.py` |
| `scripts/v7_sim_parity_audit.py` | V7 Real-vs-Sim 联调契约红队审计（缺失 token fail-closed、`simulated` 标签强校验、数学与脱敏不变量） | `uv run python scripts/v7_sim_parity_audit.py` |
| `scripts/v8_calibration_audit.py` | V8 Cost Model 校准留出隔离与脱敏红队审计（非法边界 fail-closed、零 Holdout 泄露、单调拟合不变量、密钥脱敏） | `uv run python scripts/v8_calibration_audit.py` |

## 对接真实推理服务

可直接指向任意兼容 OpenAI Chat Completions 流式协议的 HTTP(S) 服务（vLLM、SGLang、Ollama、云端网关等）。

**目标服务最小协议要求：**
- 暴露 `POST <target>/v1/chat/completions`，接受 `model`、`messages`、`stream: true`、`max_tokens`（开启 `include_usage: true` 时接受 `stream_options: {"include_usage": true}`）。
- 成功时返回 `2xx` SSE 流，逐帧输出 `data: <json>`（含 `choices[0].delta.content`）并以 `data: [DONE]` 结束；限流或异常时返回标准非 `2xx` HTTP 状态码（如 `429`、`500`、`503`）。

参考场景配置 [`scenarios/v3_real_target.yaml`](scenarios/v3_real_target.yaml)（按实际部署修改 `model`、并发与超时）：

```yaml
name: v3-real-target
model: mock-llm          # 替换为实际服务加载的模型名，如 Qwen/Qwen2.5-7B-Instruct 或 llama3.2
num_requests: 8
max_concurrency: 4
arrival_rate_rps: null
prompt_chars: 128
shared_prefix_ratio: 0.5
max_tokens: 8
timeout_s: 10.0
seed: 42
warmup_requests: 2       # 正式计时前发送并完全丢弃的预热请求数
include_usage: true      # 请求 stream_options.include_usage，优先用 usage.completion_tokens 计吞吐
extra_headers:
  X-Tenant-Id: bench-v3
  X-Trace-Tag: real-target
```

执行示例（传入 `--api-key` 时自动以 `Authorization: Bearer <key>` 覆盖自定义头，且所有日志、报告与错误输出均自动脱敏为 `***`）：

```bash
# vLLM / SGLang / 云端 OpenAI-compatible 网关
uv run infer-bench run \
  --scenario scenarios/v3_real_target.yaml \
  --target http://127.0.0.1:8000 \
  --api-key "$OPENAI_API_KEY" \
  --engine auto \
  --out reports/real_run.json

# Ollama（默认端口 11434，无需 api-key 时省略 --api-key）
uv run infer-bench sweep \
  --scenario scenarios/v3_real_target.yaml \
  --target http://127.0.0.1:11434 \
  --concurrencies 1,2,4,8 \
  --max-ttft-p95-ms 1000 \
  --stop-on-violation \
  --out-dir reports/ollama_sweep

# 本机 llama-server 一键托管（自动拉起、采集 GGUF SHA-256 溯源并退出回收）
uv run infer-bench ladder \
  --scenario scenarios/v7_llama_qwen05b.yaml \
  --concurrencies 1,2,4,8 \
  --llama-model /path/to/model.gguf \
  --llama-port 8099 \
  --out-dir reports/llama_ladder

uv run infer-bench prefix-ab \
  --scenario scenarios/v7_llama_qwen05b.yaml \
  --llama-model /path/to/model.gguf \
  --llama-port 8099 \
  --html-out reports/llama_prefix_ab/dashboard.html \
  --out-dir reports/llama_prefix_ab
```

## 文档导航

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)：系统架构图、目录与模块职责、核心设计机制（多引擎发现、SSE 字节流解析与错误隔离、`dataset.py`、`real_target`/`parity`/`profiles`、V8 闭环校准）与 v0 → v8 演进速览。
- [SPEC.md](SPEC.md)：各版本锁定需求规格、CLI 契约、数据结构与 Non-goals。
- [AGENTS.md](AGENTS.md)：多 Agent 协作角色分工与 6 条不可违背铁律。
- [CHANGELOG.md](CHANGELOG.md)：版本发布变更摘要与交付清单（最新 `v0.4.0`）。
- [LICENSE](LICENSE)：MIT 开源许可证。
- [tasks/README.md](tasks/README.md)：历史任务看板、盲赛成绩单与并行交付记录。

## 多 Agent 协作：Herdr + `pi` / `claude` 派单流程

1. 启动 Herdr 并为任务单创建隔离 worktree（严禁直接在 `main` 提交）：

```bash
cd ~/Projects/infer-bench && herdr
herdr worktree create --cwd ~/Projects/infer-bench --branch feat/t01-mock-sse --label t01-mock
# 纯 Git 备选：git worktree add ../infer-bench-t01 -b feat/t01-mock-sse
```

2. 在新 pane 启动 `pi` / `claude`（或 Codex CLI），粘贴标准派单模板（按任务单替换路径与 marker）：

```text
请先阅读 AGENTS.md、SPEC.md、src/infer_bench/schemas.py 和 tasks/<Txx>.md。
严格遵守文件边界（不要改 tests/acceptance/ 和 schemas.py）。
完成实现与单元测试，直到以下命令全部通过，并把完整原始输出和 git diff --stat 贴给我验收：
1. uv run pytest -m <marker> -v
2. uv run pytest tests/unit -v
3. uv run ruff check .
```

3. Worker 附带完整命令输出与 diff 证据交卷，一审通过后由 Tech Lead 合入 `main`：

```bash
git merge --no-ff feat/t01-mock-sse
```
