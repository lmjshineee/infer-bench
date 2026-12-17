# infer-bench v0 任务看板

派单顺序与依赖：

| 任务单 | 分支名建议 | 依赖 | 状态 | 核心交付 |
|---|---|---|---|---|
| [T01-mock-sse-server.md](T01-mock-sse-server.md) | `feat/t01-mock-sse` | 无（已合入 `main`） | `done` | `MockSSEServer`（TTFT/ITL/前缀缓存/故障断连注入） |
| [T02-load-runner-metrics.md](T02-load-runner-metrics.md) | `feat/t02-runner-metrics` | `T01` 已合入（已合入 `main`） | `done` | YAML 场景、分位数聚合、并发压测与 SSE 解析 |
| [T03-cli-regression-gate.md](T03-cli-regression-gate.md) | `feat/t03-cli-compare` | `T01` + `T02` 已合入（已合入 `main`） | `done` | `compare_reports` SLO 门禁与 `cli.py` 三个子命令 |

## v1 · 高并发同题盲赛

| 任务单 | 分支名 | 依赖 | 状态 | 核心交付 |
|---|---|---|---|---|
| [V1A-python-opt.md](V1A-python-opt.md) | `feat/v1-python-opt` | v0 已合入 `main` | `done` | 移除连接池暗上限、goodput 口径与热路径优化 |
| [V1B-rust-engine.md](V1B-rust-engine.md) | `feat/v1-rust-engine` | v0 已合入 `main` | `done` | `engines/rust` 高性能 Rust CLI，输出同构 JSON 报告 |
| [V1C-cpp-engine.md](V1C-cpp-engine.md) | `feat/v1-cpp-engine` | v1 已合入 `main` | `done` | `engines/cpp` C++20 + libcurl 高并发引擎 + ASan/UBSan 单测 |
| [V1D-rust-fast-mock.md](V1D-rust-fast-mock.md) | `feat/v1-rust-mock` | V1B 已合入 `main` | `done` | `infer-bench-rs mock` 高并发 keep-alive SSE 靶机 |
| [V1E-cpp-multithread.md](V1E-cpp-multithread.md) | `feat/v1-cpp-mt` | V1C + V1D 已合入 `main` | `done` | Claude Code C++20 多线程优化，挑战 Rust 142k tok/s |

## v1 最终成绩单（6000 请求 × 200 并发，Rust 高速靶机，3 轮中位数）

| 选手 | 总耗时 | 首字 P95 / P99 延迟 | 逐字 P95 延迟 | 吞吐 | 峰值内存 |
|---|---:|---:|---:|---:|---:|
| Rust 版（`infer-bench-rs`） | 0.681s | 8.43 / 9.63ms | 2.43ms | 142,936 tok/s | 31.2 MB |
| C++20 多线程（Claude Code） | 0.719s | 8.20 / 8.82ms | 1.76ms | 135,981 tok/s | 22.1 MB |
| Python 调优版 | 0.875s | 9.86 / 14.99ms | 3.02ms | 128,431 tok/s | 61.5 MB |
| C++20 单线程（DS 4.1 基线） | 0.985s | 12.22 / 12.92ms | 3.62ms | 98,768 tok/s | 22.0 MB |

## v2 · 统一多引擎 CLI 集成

| 任务单 | 分支名 | 依赖 | 状态 | 核心交付 |
|---|---|---|---|---|
| [V2A-engine-dispatcher.md](V2A-engine-dispatcher.md) | `feat/v2a-engine-dispatcher` | v1 已合入 `main`（已合入 `main`） | `done` | `engines.py` 多引擎发现、fail-closed 解析与子进程调度 |
| [V2B-unified-cli.md](V2B-unified-cli.md) | `feat/v2b-unified-cli` | `V2A` 已合入 `main`（已合入 `main`） | `done` | `cli.py` 集成 `engines` 子命令与 `--engine` / `--engine-bin` |

## v3 · 真实推理服务适配与 4-Agent 并行混编

| 任务单 | 负责 Agent | 分支名 | 依赖 | 状态 | 核心交付 |
|---|---|---|---|---|---|
| [V3A-rust-real-target.md](V3A-rust-real-target.md) | `pi`（DS 4.1） | `feat/v3-rust-real-target` | v3 契约已上 `main`（已合入 `main`） | `done` | `engines/rust/` 支持预热、usage、自定义头与 429 分类 |
| [V3B-cpp-real-target.md](V3B-cpp-real-target.md) | Claude Code | `feat/v3-cpp-real-target` | v3 契约已上 `main`（已合入 `main`） | `done` | `engines/cpp/` 支持预热连接池复用、usage、自定义头与非 2xx 优先级修复 |
| [V3C-codex-chaos-redteam.md](V3C-codex-chaos-redteam.md) | Codex CLI | `feat/v3-chaos-redteam` | v3 契约已上 `main`（已合入 `main`） | `done` | `scripts/v3_chaos_arena.py` 混沌靶机与跨引擎 Red-Team 擂台 |

### v3 混沌红队三引擎大考成绩单（`scripts/v3_chaos_arena.py --engines python,rust,cpp`）

| 对抗场景 | Python | Rust | C++20 |
|---|---:|---:|---:|
| `split_utf8_and_sticky` | PASS | PASS | PASS |
| `rate_limit_429_storm` | PASS | PASS | PASS |
| `mid_stream_disconnect_and_malformed` | PASS | PASS | PASS |
| `warmup_and_headers` | PASS | PASS | PASS |

## v4 · 同模（DS 4.1）× 三 Harness 同题盲赛（`infer-bench suite`）

| 选手 Harness | 分支名 | 耗时 | 核心代码 | 新增单测 | 综合评分 | 裁定 |
|---|---|---:|---:|---:|---:|---|
| Codex CLI | `feat/v4-codex` | ~14.0 min | 665 行 | 52 条（250 全绿） | **9.5（冠军）** | `done`（已 `--no-ff` 合入 `main`） |
| Claude Code | `feat/v4-claude` | ~9.0 min | 551 行 | 51 条（249 全绿） | 9.2 | 未合入（已清理） |
| `pi` | `feat/v4-pi` | ~6.5 min | 521 行 | 17 条（215 全绿） | 9.0 | 未合入（已清理） |

## v5 · `v4.1-flash-fast` × 三 Harness 同题盲赛（`infer-bench sweep`）

| 选手 Harness | 分支名 | 耗时（vs V4） | 核心代码 | 新增单测 | 综合评分 | 裁定 |
|---|---|---:|---:|---:|---:|---|
| Codex CLI | `feat/v5-codex` | ~7.8 min（1.8×） | 512 行 | 61 条（316 全绿） | **9.7（二连冠）** | `done`（已 `--no-ff` 合入 `main`） |
| `pi` | `feat/v5-pi` | ~2.9 min（2.2×） | 468 行 | 24 条（279 全绿） | 9.1 | 未合入（已清理） |
| Claude Code | `feat/v5-claude` | ~6.3 min（1.4×） | 485 行 | 35 条（290 全绿） | 8.9 | 未合入（已清理） |

## v6 · 按特长三线并行分工（零文件冲突，已三合一总装上 `main`）

| 任务单 | 负责 Agent | 分支名 | 专属交付 | 评分 | 状态 |
|---|---|---|---|---:|---|
| [V6A-pi-dashboard.md](V6A-pi-dashboard.md) | `pi`（`v4.1-flash-fast`） | `feat/v6a-pi-dashboard` | `dashboard.py` 离线单文件 HTML/SVG 交互式战报 | 9.6 | `done`（已合入 + 挂接 `infer-bench report`） |
| [V6B-claude-dataset.md](V6B-claude-dataset.md) | Claude Code（`v4.1-flash-fast[1m]`） | `feat/v6b-claude-dataset` | `dataset.py` 真实 JSONL 负载集采样与思维链拆分 | 9.4 | `done`（已合入 `main`） |
| [V6C-codex-ci-redteam.md](V6C-codex-ci-redteam.md) | Codex CLI（`v4.1-flash-fast`） | `feat/v6c-codex-ci-redteam` | `ci_gate.py` JUnit/GitHub 门禁与 `v6_e2e_redteam.py` | 9.8 | `done`（已合入 + 挂接 `infer-bench ci-gate`） |

## v7 · 真实模型接入 × `llm_server` 联动对账（标准非 `fast` 模型，三线零冲突并行，已总装上 `main`）

> 前置已完成：`/Users/yunni/Projects/llm_server/src/cli/replay.ts`（`9e8061c`，`pnpm check` 115/115 全绿）以及 `SPEC.md` §12、`schemas.py`、`tests/acceptance/test_v7_acceptance.py` 锁定契约。

| 任务单 | 负责 Agent（`opencode-go/deepseek-v4.1-flash`，非 `fast`） | 分支名 | 耗时 | 专属交付 | 专项测试 | 评分 | 状态 |
|---|---|---|---:|---|---:|---:|---|
| [V7A-claude-real-target.md](V7A-claude-real-target.md) | Claude Code | `feat/v7a-claude-real-target` | ~11.8 min | `real_target.py` 真实目标探活、`llama-server` 托管、数据集直通与逐请求 Trace | 9/9 | 9.5 | `done`（已合入 + 挂接 `probe`/`run`） |
| [V7B-codex-sim-bridge.md](V7B-codex-sim-bridge.md) | Codex CLI | `feat/v7b-codex-sim-bridge` | ~20.8 min | `sim_bridge.py` `llm_server` 回放桥、Real vs Sim 对账与 `v7_sim_parity_audit.py` | 15/15 + 4/4 | **9.8** | `done`（已合入 + 挂接 `parity`） |
| [V7C-pi-parity-dashboard.md](V7C-pi-parity-dashboard.md) | `pi` | `feat/v7c-pi-parity-dashboard` | ~4.7 min | `parity_dashboard.py` Real vs Sim 单次/阶梯离线 HTML/SVG 战报 | 14/14 | 9.6 | `done`（已合入 + `report` 自动路由） |

### v7 本机真机联调实测摘要（Apple M5 / `llama-server` v1.1.1 / `Qwen2.5-0.5B-Instruct Q4_K_M` vs `llm_server` `measured-m5-q4-0.5b`）
- **单流校准对齐（`c=1`）**：实测 `212.1 tok/s` / `TTFT P95 28.3 ms` vs 模拟 `210.6 tok/s`（`-0.7%`） / `27.3 ms`（`-3.7%`），`makespan` 偏差仅 `+0.7%`。
- **并发阶梯偏差暴露（`c=1..16`）**：随并发升至 `2/4/8/16`，模拟相对实测吞吐偏差由 `-0.7%` 递增至 `+28.9% / +41.0% / +50.0% / +58.1%`（实测 `c=8→16` 吞吐仅微增 `548→590 tok/s`，`TTFT P95` 与 `TPOT P50` 翻倍至 `275 ms` / `19.0 ms`），量化暴露真实 prefill/decode 交错抢占开销。
- **真实客户端前缀缓存加速（`c=1`，6 请求）**：`cache_prompt=False` `TTFT P50 = 48.31 ms` → `cache_prompt=True` `TTFT P50 = 17.91 ms`（**2.70× 加速 / -62.9%**，`cached_tokens = 285..462`）。

## v8 · 真机-模拟闭环校准与一键阶梯对账（三线零冲突并行，标准非 `fast` 模型）

> 前置已完成：`/Users/yunni/Projects/llm_server/src/cli/replay.ts` 支持 `engine.cost` 候选覆写与 `+override` 诚实标注（`pnpm check` 18/18 文件、116/116 测试全绿），以及 `SPEC.md` §13、`schemas.py`、`sim_bridge.py`、`tests/acceptance/test_v8_acceptance.py` 锁定契约。

| 任务单 | 负责 Agent（标准非 `fast` 模型） | 分支名 | 专属交付 | 评分 / 细化验证 | 状态 |
|---|---|---|---|---|---:|---|
| [V8A-claude-ladder-runner.md](V8A-claude-ladder-runner.md) | Claude Code | `feat/v8a-claude-ladder-runner` | `ladder_runner.py` 一键并发阶梯 Trace 采集与前缀缓存 A/B 对照 | 10/10（7 单测 + 3 验收） | `done`（已合入 `main` + 挂接 `parity-ladder`） |
| [V8B-codex-calibrator.md](V8B-codex-calibrator.md) | Codex CLI | `feat/v8b-codex-calibrator` | `calibrator.py` 留出隔离 Cost Model 拟合器与 `v8_calibration_audit.py` | 4/4 审计 + 10 单测 + 3 验收 | `done`（已合入 `main` + 挂接 `calibrate`） |
| [V8C-pi-calibration-dashboard.md](V8C-pi-calibration-dashboard.md) | `pi` | `feat/v8c-pi-calibration-dashboard` | `calibration_dashboard.py` Before/After 三曲线离线 HTML/SVG 战报 | 9 单测 + 1 验收 | `done`（已合入 `main` + `report` 自动路由） |
