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
