# infer-bench v0 任务看板

派单顺序与依赖：

| 任务单 | 分支名建议 | 依赖 | 状态 | 核心交付 |
|---|---|---|---|---|
| [T01-mock-sse-server.md](T01-mock-sse-server.md) | `feat/t01-mock-sse` | 无（已合入 `main`） | `done` | `MockSSEServer`（TTFT/ITL/前缀缓存/故障断连注入） |
| [T02-load-runner-metrics.md](T02-load-runner-metrics.md) | `feat/t02-runner-metrics` | `T01` 已合入（立即可派） | `ready` | YAML 场景、分位数聚合、并发压测与 SSE 解析 |
| [T03-cli-regression-gate.md](T03-cli-regression-gate.md) | `feat/t03-cli-compare` | 依赖 `T01` + `T02` 合入 | `pending` | `compare_reports` SLO 门禁与 `cli.py` 三个子命令 |
