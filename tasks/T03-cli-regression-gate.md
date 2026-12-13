# T03 · SLO 回归对比器与 CLI 入口

## 1. 任务目标
实现 `src/infer_bench/compare.py` 的两次压测报告回归判定逻辑，以及 `src/infer_bench/cli.py` 的 `mock` / `run` / `compare` 三个子命令入口。

## 2. 严格文件边界
- **允许修改 / 新增**：
  - `src/infer_bench/compare.py`
  - `src/infer_bench/cli.py`
  - `tests/unit/test_t03_cli_compare.py`（必须新增单测：边界阈值、缺失字段/文件返回码 1、回归超限返回码 2）
- **严禁修改**：
  - `tests/acceptance/**`、`src/infer_bench/schemas.py`、`mock_server.py`、`runner.py`、`metrics.py`、`scenario.py`、`SPEC.md`、`AGENTS.md`。

## 3. 接口契约与必防陷阱
1. **`compare.py`**：
   - 计算并记录 `deltas`：TTFT P95 变化百分比、ITL P95 变化百分比、吞吐（`output_tokens_per_sec`）变化百分比、候选 `error_rate`。
   - 判定失败条件（满足任意一条即 `passed=False` 并向 `failures` 追加可读原因）：
     - TTFT P95 增幅 > `rules.max_ttft_p95_pct`
     - ITL P95 增幅 > `rules.max_itl_p95_pct`
     - 吞吐降幅 > `rules.max_throughput_drop_pct`（注意区分增长与下降方向！）
     - `candidate.error_rate > rules.max_error_rate`
     - 若 baseline 或 candidate 缺少必要延迟统计（`None`）导致无法完成对比，同样判失败并说明原因。
2. **`cli.py`**：
   - 使用标准库 `argparse`，支持 `SPEC.md` 第 4 节的全部子命令与参数。
   - `mock`：启动 `MockSSEServer`，打印监听地址直到收到 `KeyboardInterrupt` 优雅退出。
   - `run`：加载 YAML，调用 `run_benchmark`，自动创建父目录并将 `report.to_dict()` 格式化写入 `--out`，并在标准输出打印简要汇总表。
   - `compare`：读取两个 JSON 报告，执行 `compare_reports` 并打印对比摘要。**退出码硬约定**：通过返回 `0`，SLO 回归失败返回 `2`，参数/文件缺失/JSON 解析失败返回 `1`（切勿让未捕获异常打印 traceback 退出）。

## 4. 机检验收命令
```bash
uv run pytest -m t03 -v
uv run pytest tests/unit/test_t03_cli_compare.py -v
uv run ruff check .
```

## 5. 交卷汇报格式
严格按 `AGENTS.md` 第 6 条汇报完整命令输出与 `git diff --stat`。
