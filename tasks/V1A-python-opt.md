# V1A · Python 高并发引擎调优

## 1. 任务目标
在保持 v0 全部契约与 121 条既有测试全绿的前提下，消除 Python 压测器在高并发（`max_concurrency=200`）下的客户端暗瓶颈与口径缺陷，并在统一擂台 `scripts/v1_arena.py` 上显著跑赢 v0 基线。

## 2. 严格文件边界
- **允许修改 / 新增**：
  - `src/infer_bench/runner.py`
  - `src/infer_bench/metrics.py`
  - `tests/unit/test_t02_runner_metrics.py`
  - `tests/unit/test_v1_python_opt.py`（可选新增）
- **严禁修改**：
  - `tests/acceptance/**`、`src/infer_bench/schemas.py`、`src/infer_bench/mock_server.py`、`scripts/v1_arena.py`、`scenarios/v1_high_conc.yaml`、`SPEC.md`、`AGENTS.md`、`engines/**`。

## 3. 优化与修复要求
1. **消除 100 连接池暗上限**：`aiohttp.ClientSession()` 默认 `TCPConnector(limit=100)` 会在 `max_concurrency=200` 时悄悄排队。必须显式传入 `aiohttp.TCPConnector(limit=0, limit_per_host=0)`，让 `asyncio.Semaphore(scenario.max_concurrency)` 成为唯一并发上限（同时保持 session 优雅关闭，无 `ResourceWarning`）。
2. **`rps` 统一为 goodput 口径**：在 `metrics.py` 中将 `rps` 改为 `completed_requests / duration`（与 `output_tokens_per_sec` 一致，失败请求不计入成功吞吐）；同步更新 `tests/unit/test_t02_runner_metrics.py` 中断言旧口径的测试，并新增全失败场景下 `rps == 0.0` 的单测。
3. **补全参数校验**：在 `run_benchmark` 入口处也校验 `arrival_rate_rps is not None and arrival_rate_rps <= 0`（抛 `ValueError`）。
4. **热路径减负**：仅使用现有依赖与标准库，优化高并发热路径（例如减少 per-request / per-chunk 重复对象创建与 JSON 序列化开销）。

## 4. 机检验收命令（全部通过方可交卷）
```bash
uv run pytest -v -W error::DeprecationWarning -W error::ResourceWarning
uv run ruff check .
uv run python scripts/v1_arena.py --label v1-python-opt -- uv run infer-bench
```

## 5. 交卷汇报
提交到分支 `feat/v1-python-opt`，并严格按 `AGENTS.md` 第 6 条汇报 4 块内容。
