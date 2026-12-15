# V3C · Red-Team 混沌靶机与跨引擎对抗擂台（Codex CLI）

## 1. 任务目标
实现 `scripts/v3_chaos_arena.py` 确定性混沌 Mock 服务端与跨引擎对抗评测 CLI（Red Team），用极端的真实网络/协议边缘故障同时拷打 Python / Rust / C++20 三套引擎，并编写对应的单元测试。

## 2. 严格文件边界
- **允许修改 / 新增**：
  - `scripts/v3_chaos_arena.py`
  - `tests/unit/test_v3_chaos.py`
- **严禁修改**：
  - `src/**`、`engines/**`、`tests/acceptance/**`、`scenarios/**`、`scripts/v1_arena.py`、`SPEC.md`、`AGENTS.md`。

## 3. 接口契约与必防陷阱
1. **CLI 契约（`scripts/v3_chaos_arena.py`）**：
   - 参数：`--engines python,rust,cpp`（逗号分隔，默认 `python`；校验每个引擎名属于 `("python", "rust", "cpp")`，无效参数或所选引擎不可用时返回退出码 `1` 并在 stderr 打印清晰错误）以及可选 `--json-out <path>`。
   - 退出码：`0` = 所有选中引擎通过全部对抗场景；`2` = 至少一个引擎违背不变量；`1` = 参数或运行环境错误。
   - `--json-out` 写入 JSON 对象，必须包含：
     - `"passed"`: `bool`
     - `"engines"`: `list[str]`（按参数顺序）
     - `"scenarios"`: `dict[str, dict[str, {"passed": bool, "failures": list[str]}]]`
   - 标准输出打印清晰的 `scenario × engine` 矩阵战报（含每个失败的具体不变量原因）。
2. **4 个必选确定性对抗场景**：
   - `split_utf8_and_sticky`：单帧内将多字节 UTF-8（如 `"你好🚀"`）在字节中间劈开分两次发送 + 多帧粘包同一 TCP chunk + `include_usage: true` 与 `usage.completion_tokens` 校验。断言：`failed_requests == 0`、无 `invalid_json`/`invalid_payload`、token 计数采用 `usage.completion_tokens`。
   - `rate_limit_429_storm`：确定性注入 HTTP `429`（含 `Retry-After` 头且响应体故意带 `data: [DONE]\n\n` 诱饵）与 `503` 混杂正常请求。断言：`http_429` 与 `http_503` 精确计数、错误请求绝不污染 TTFT/ITL/E2E、`rps` 为 goodput 口径。
   - `mid_stream_disconnect_and_malformed`：同时混杂 4 类恶意流——发送 2 token 后无 `[DONE]` 断连（`incomplete_stream`）、半截 JSON 帧截断（`invalid_json`）、非法 `usage.completion_tokens` 类型（`invalid_payload`）、以及正常完成流。断言：全部错误各自精确分类，成功请求分位数正常且不受失败请求污染。
   - `warmup_and_headers`：配置 `warmup_requests > 0`、`--api-key` 与 `extra_headers`（预热期间全部返回 `503`，正式期间全部 `200`）。断言：服务端真实收到 `warmup_requests + num_requests` 次请求且每次均带完整头与 `Authorization: Bearer ...`，但报告中 `total_requests == num_requests` 且 `failed_requests == 0`、`errors == {}`！
3. **执行隔离与反作弊**：
   - 每个场景必须通过真实子进程调用 `sys.executable -m infer_bench.cli run --engine <name> ...`（或对应的 `discover_engine(name).executable`）并经 `BenchmarkReport.from_dict(...)` 校验，不得绕过引擎实现。
   - 混沌服务端仅监听 `127.0.0.1:0`（临时端口），清理彻底无 `ResourceWarning`。
4. **单元测试（`tests/unit/test_v3_chaos.py`）**：
   - 设置 `pytestmark = pytest.mark.v3_chaos`。
   - 覆盖参数校验（非法引擎名退出码 `1`）、全部 4 个混沌场景在 `python` 引擎上通过、以及当某引擎违背不变量时返回退出码 `2` 并正确输出失败矩阵。

## 4. 机检验收命令（全部通过方可交卷）
```bash
uv run --no-sync pytest -m v3_chaos -v
uv run --no-sync python scripts/v3_chaos_arena.py --engines python
uv run --no-sync ruff check .
```

## 5. 交卷汇报
提交到分支 `feat/v3-chaos-redteam`，并严格按 `AGENTS.md` 第 6 条汇报 4 块内容。
