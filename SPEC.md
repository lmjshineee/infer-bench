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

## 8. v3 路线：真实推理服务适配与混沌抗压

### 8.1 v3 目标
让 Python / Rust（`infer-bench-rs`）/ C++20（`infer-bench-cpp`）三套引擎完整适配真实 OpenAI-compatible 流式推理服务（vLLM / SGLang / Ollama / 云端 API），并由独立 Red-Team 混沌测试套件进行跨引擎对抗验证。

### 8.2 v3 明确 Non-goals
- 不修改 `BenchmarkReport` 既有 13 个字段（保持 Python / Rust / C++ 报告完全同构）。
- 不实现非 OpenAI 协议。
- 不在客户端静默重试失败请求（`429` / `5xx` / 超时 / 断流均必须显式计数与分类）。

### 8.3 `ScenarioConfig` 向后兼容扩展（3 个可选字段）
1. `warmup_requests: int = 0`（严格整数且 `>= 0`，拒绝 `bool`）：
   - 正式计时窗口开始前，先按并发上限 `max_concurrency` 发送 `warmup_requests` 次完整预热请求（遵循 `timeout_s`、`api_key`、`extra_headers`、`include_usage`）。
   - 预热请求的成败、延迟与错误**完全丢弃**，绝不计入 `total_requests`、`completed_requests`、`failed_requests`、`errors`、`duration_s` 或任何分位数。
   - 正式压测请求仍严格使用 `generate_prompts(scenario)` 生成的确定性提示词列表。
2. `include_usage: bool = False`（严格布尔值，拒绝整数或字符串）：
   - 为 `true` 时，请求 JSON 必须附带 `"stream_options": {"include_usage": true}`；为 `false` 时省略 `stream_options`。
   - SSE 解析时，若任意有效 JSON 帧包含非 `null` 的顶层 `"usage"` 字段，必须校验其为 JSON 对象（否则判为 `invalid_payload`）；若 `"usage.completion_tokens"` 存在且非 `null`，必须为非负整数（拒绝 `bool`、浮点、负数与字符串，否则判为 `invalid_payload`）。
   - 仅当请求以 `data: [DONE]` 成功结束且观测到合法 `usage.completion_tokens` 时，取最后一个合法值作为该请求的 `output_tokens`；否则回退为有效 `delta.content` token chunk 数。仅含 `usage` 且 `choices: []` 的帧不得触发 TTFT/ITL 采样。
3. `extra_headers: dict[str, str] = {}`（YAML 扁平 `string -> string` 映射）：
   - 键必须为非空字符串、值必须为字符串，且键值均禁止包含 `\r` 或 `\n`。
   - 附加到每次预热与正式 HTTP 请求；若传入 `--api-key`，则 `Authorization: Bearer <key>` 优先生效（覆盖 `extra_headers` 中大小写任意的 `Authorization`）。

### 8.4 HTTP 错误优先级硬规则
非 2xx 响应（如 `429`、`500`、`503`）必须直接归类为 `http_<status>`，绝不可因为响应体中包含 `data: [DONE]` 或非法 JSON 而误判为成功或 `invalid_json`。

### 8.5 Red-Team 混沌擂台契约（`scripts/v3_chaos_arena.py`）
- CLI 契约：`uv run python scripts/v3_chaos_arena.py --engines python,rust,cpp [--json-out <path>]`
- 至少覆盖 4 类确定性对抗场景：`split_utf8_and_sticky`、`rate_limit_429_storm`、`mid_stream_disconnect_and_malformed`、`warmup_and_headers`。
- 退出码：`0` 全部选中引擎通过全部不变量；`2` 存在引擎违背不变量；`1` 参数或运行时错误。
- `--json-out` 输出 JSON 对象，包含 `passed`（`bool`）、`engines`（`list[str]`）及 `scenarios`（每个场景含每个引擎的 `passed: bool` 与 `failures: list[str]`）。

### 8.6 v3 锁定契约
`src/infer_bench/schemas.py` 与 `tests/acceptance/test_v3_acceptance.py`。

## 9. v4 路线：矩阵压测与 SLO 战报流水线（`infer-bench suite`）

### 9.1 v4 目标
提供产品级 `infer-bench suite` 子命令，通过单一 YAML 配置一键编排「多引擎 × 多场景 × 多轮中位数 + 可选基线 SLO 回归门禁」，自动产出机器可读的 `summary.json` 与人类可读的 `report.md` 战报。

### 9.2 CLI 契约
```text
infer-bench suite --config <suite.yaml> --out-dir <dir> [--target <base_url>] [--api-key <key>]
```

退出码硬约定：
- `0`：全部 `(case, engine)` 单元运行成功且全部 SLO 门禁通过。
- `2`：至少一个单元运行失败（如引擎非 0 退出/畸形报告）或触发任意 SLO 回归失败（`summary.json` 与 `report.md` 仍须写出）。
- `1`：参数错误、配置缺失/非法、缺少目标 URL（YAML 与 CLI 均未提供 `target`）、所选引擎不可用、基线文件缺失或非法、输出目录不可写（单行错误输出到 stderr，绝不输出 traceback）。

### 9.3 `suite.yaml` 配置与路径契约
- 允许字段：`name`（必填非空字符串）、`target`（可选非空字符串或 `null`）、`engines`（非空列表，每项属于 `python` / `rust` / `cpp`，保序去重或拒重复均可但须校验合法）、`rounds`（整数 `>= 1`，默认 `1`）、`warmup_rounds`（整数 `0 <= warmup_rounds < rounds`，默认 `0`）、`rules`（可选映射，覆盖 `CompareRules` 的非负阈值）、`cases`（非空列表，每项含必填 `name`、必填 `scenario`、可选 `baseline`，`case.name` 不可重复）。未知字段一律拒绝（`ValueError`）。
- 相对路径：`case.scenario` 与 `case.baseline` 若为相对路径，须相对于 `suite.yaml` 所在目录解析。

### 9.4 多轮中位数与门禁契约
- 每个 `(case, engine)` 依次执行 `rounds` 轮真实引擎调用（原始报告写入 `<out_dir>/runs/<case>__<engine>__round_<n>.json`），丢弃前 `warmup_rounds` 轮，仅对剩余 `rounds - warmup_rounds` 轮计算字段级中位数 `median_report`：
  - 若任一计入轮次缺失某项延迟统计（`None`），则该项中位数必须为 `None`（fail-closed）。
  - 若任一计入轮次执行失败，记录脱敏错误（`api_key` 替换为 `***`）到该单元 `failures` 并继续执行其余单元，不中断整套 suite。
- 门禁判定：
  - 配置了 `case.baseline` 时，使用 `compare_reports(baseline, median_report, config.rules)`；
  - 未配置 `case.baseline` 时，仍须校验 `median_report.error_rate <= config.rules.max_error_rate`（超限即失败）。
- 产物要求：`out_dir/summary.json`（符合 `SuiteReport.to_dict()`）与 `out_dir/report.md`（包含套件名、状态 `PASS`/`FAIL`、各 `case × engine` 关键指标与失败原因）；`api_key` 严禁泄露到 stdout、stderr、`summary.json` 或 `report.md`。

### 9.5 v4 锁定契约
`src/infer_bench/schemas.py`（`SuiteCaseConfig` / `SuiteConfig` / `SuiteCaseResult` / `SuiteReport`）与 `tests/acceptance/test_v4_acceptance.py`。

## 10. v5 路线：并发阶梯扫频与 SLO 饱和拐点寻优（`infer-bench sweep`）

### 10.1 v5 目标
提供 `infer-bench sweep` 子命令，对同一场景按递增并发阶梯自动压测并校验绝对 SLO 上限，自动找出满足 SLO 的最大安全并发（`max_safe_concurrency`）与峰值安全吞吐（`peak_safe_tok_s`），输出 `summary.json` 与 `report.md`。

### 10.2 CLI 契约
```text
infer-bench sweep --scenario <path.yaml> --target <base_url> --concurrencies <c1,c2,...> --out-dir <dir> [--engine python|rust|cpp|auto] [--engine-bin <path>] [--api-key <key>] [--max-ttft-p95-ms <ms>] [--max-itl-p95-ms <ms>] [--max-e2e-p95-ms <ms>] [--max-error-rate <ratio>] [--stop-on-violation]
```

退出码硬约定：
- `0`：扫频完成且至少存在一个并发阶梯满足全部 SLO 约束（`max_safe_concurrency is not None`）。
- `2`：没有任何并发阶梯满足 SLO（`max_safe_concurrency is None`，含所有阶梯均超限或执行失败；仍须写出 `summary.json` 与 `report.md`）。
- `1`：参数错误、场景缺失/非法、`--concurrencies` 非法（空/非正整数/重复）、SLO 阈值为负或非有限数、所选引擎不可用或输出目录不可写（单行错误输出到 stderr，绝不输出 traceback）。

### 10.3 扫频执行与 SLO 判定契约
- `--concurrencies` 解析为严格正整数列表，必须非空、无重复，并按升序执行（如 `8,2,4` 排序为 `[2, 4, 8]`；若含 `0`、负数、非整数或重复值则抛出 `ValueError`）。
- 每个并发阶梯 `c` 必须完整保留原始场景 YAML 的全部字段（含 v3 的 `warmup_requests`、`include_usage`、`extra_headers` 等），仅将 `max_concurrency` 覆写为 `c`（严禁篡改用户原 YAML 文件），并将原始报告写入 `<out_dir>/steps/c<c>.json`。
- 绝对 SLO 判定（所有非 `None` 阈值均为包含上限 `<=`）：
  - `error_rate <= rules.max_error_rate`（默认 `0.01`）。
  - 若设置了 `max_ttft_p95_ms` / `max_itl_p95_ms` / `max_e2e_p95_ms`：对应分位数须 `<=` 阈值；若报告该延迟桶为 `None`（如全失败），必须 fail-closed 判为违背 SLO。
  - 若某并发阶梯引擎执行失败（如 `EngineExecutionError`），记录脱敏错误（`api_key` 替换为 `***`）到该步 `failures`、`passed=False`、`report=None`。
- `--stop-on-violation`：启用后一旦某阶梯 `passed=False`，立即停止后续更高并发阶梯，并置 `stopped_early=True`（若最后一个阶梯失败则仍可设 `stopped_early=False` 或仅在跳过剩余阶梯时为 `True`：准确定义为**实际跳过了至少 1 个后续阶梯时 `stopped_early=True`**）。
- 容量汇总：`max_safe_concurrency` 取所有 `passed=True` 阶梯中的最大 `concurrency`（无则 `None`）；`peak_safe_tok_s` 取所有 `passed=True` 阶梯中 `report.output_tokens_per_sec` 的最大值（无则 `0.0`）。
- 产物要求：写出 `<out_dir>/summary.json`（`SweepReport.to_dict()`）与 `<out_dir>/report.md`（含容量结论、阶梯明细表与失败原因）；`api_key` 严禁泄露到 stdout、stderr、`summary.json` 或 `report.md`。

### 10.4 v5 锁定契约
`src/infer_bench/schemas.py`（`SweepSloRules` / `SweepStepResult` / `SweepReport`）与 `tests/acceptance/test_v5_acceptance.py`。

## 11. v6 路线：三线特长分工并行（可视化战报 × 真实负载集 × CI 门禁与红队）

### 11.1 v6 目标与分工原则
不再同题盲赛，按各 Agent 实测特长拆分为 3 条完全互不重叠的独立交付线并行开发，全部完成后由架构师统一总装进入 `cli.py`：
- **V6A（`pi`）· 离线可视化战报**：`src/infer_bench/dashboard.py`
- **V6B（Claude Code）· 真实负载数据集与思维链解析**：`src/infer_bench/dataset.py`
- **V6C（Codex CLI）· CI 质量门禁导出与全链路红队**：`src/infer_bench/ci_gate.py`、`scripts/v6_e2e_redteam.py`

### 11.2 V6A 离线 HTML/SVG 战报契约（`dashboard.py`）
- `detect_report_kind(payload)` 自动识别 `run`（`BenchmarkReport`）、`suite`（`SuiteReport`）与 `sweep`（`SweepReport`）三种 JSON 结构，无法识别抛出 `ValueError`。
- `load_report_artifact(path)` 读取并反序列化为对应强类型 Report 对象。
- `render_dashboard_html(report, *, title=None, api_key=None)` 产出单文件离线 HTML5 文档：
  - **严禁外部网络依赖**：不得出现任何外链 `<script src="http...">`、`<link href="http...">` 或 `@import url(http...)`。
  - **内联 SVG 图表**：`sweep` 含并发阶梯折线图与安全拐点展示；`suite` 含多引擎对比柱状图与矩阵表；`run` 含分位数延迟分布图与指标卡。
  - **严格 XSS 转义与密钥脱敏**：全部外部文本（场景名、目标 URL、标题、失败原因、错误键）必须 HTML 转义，传入 `api_key` 时全文替换为 `***`。
- `write_dashboard_html(input_path, out_path, *, title=None, api_key=None)` 加载、渲染并写出 UTF-8 文件。

### 11.3 V6B 真实数据集与思维链拆分契约（`dataset.py`）
- `classify_length_bucket(char_len, *, short_max=256, medium_max=1024)`：校验 `char_len >= 0` 与 `0 < short_max < medium_max`，按 `<= short_max` → `"short"`、`<= medium_max` → `"medium"`、其余 `"long"` 分类。
- `load_jsonl_dataset(path, *, short_max=256, medium_max=1024, skip_invalid=False)`：
  - 同时兼容 **OpenAI Chat JSONL**（`messages`，支持纯文本与多模态文本块拼接）、**ShareGPT JSONL**（`conversations` 含 `system`/`human`/`user`）与 **纯 prompt JSONL**（`prompt`）。
  - 忽略空行；畸形 JSON 或缺失非空用户提示词时，默认抛出含行号的 `ValueError`，`skip_invalid=True` 时记入 `skipped_lines`；若最终有效样本数为 0，必须 fail-closed 抛出 `ValueError`。
  - 返回 `(list[DatasetSample], DatasetSummary)`。
- `sample_dataset(samples, *, count, seed=42, bucket=None, shared_prefix_ratio=0.0, shared_prefix="")`：
  - 使用局部 `random.Random(seed)` 实现完全可复现采样（禁止污染全局随机状态）；校验 `count >= 1`、`0.0 <= shared_prefix_ratio <= 1.0` 及桶过滤后样本非空。
  - 当 `count > len(pool)` 时确定性循环/有放回补齐；按 `shared_prefix_ratio` 注入 `shared_prefix` 并标记 `prefix_group`（`"shared"` / `"unique"`），且绝不原地修改输入样本对象。
- `extract_reasoning_split(chunks)`：解析 OpenAI 兼容 SSE chunk 字典序列，将 `delta.reasoning_content`（或兜底 `delta.reasoning`）与 `delta.content` 分别拼接并计数，返回 `ReasoningSplit`，对空 `choices` / `None` / 仅 `usage` 的尾块安全容错。

### 11.4 V6C CI 门禁与端到端红队契约（`ci_gate.py` + `scripts/v6_e2e_redteam.py`）
- `evaluate_ci_gate(payload, *, api_key=None)` 自动识别 `compare`、`suite`、`sweep` 三类 JSON 产物，产出脱敏后的 `CiGateSummary`（非合法结构抛出 `ValueError`）。
- `render_junit_xml(summary, payload, *, api_key=None)` 产出可被 `xml.etree.ElementTree.fromstring` 严格解析的 JUnit XML（含 `<testsuite>`、逐项 `<testcase>` 及失败项 `<failure>`），自动剔除非法 XML 1.0 控制字符并脱敏 `api_key`。
- `render_github_summary(summary, payload, *, api_key=None)` 产出 GitHub Actions Step Summary / PR 评论 Markdown，表格单元转义且脱敏 `api_key`。
- `export_ci_gate(input_path, *, junit_out=None, markdown_out=None, api_key=None)` 写出指定产物并返回填充路径的 `CiGateSummary`。
- `scripts/v6_e2e_redteam.py [--json-out <path>]`：覆盖 4 项确定性对抗审计（`secret_leak_audit`、`malicious_config_rejection`、`sweep_stop_and_no_safe_contract`、`ci_gate_roundtrip_audit`），退出码 `0` 全过、`2` 存在违背、`1` 运行错误，`--json-out` 输出 `{"passed": bool, "checks": [...]}`。

### 11.5 v6 锁定契约
`src/infer_bench/schemas.py`（`DatasetSample` / `DatasetSummary` / `ReasoningSplit` / `CiGateSummary`）与 `tests/acceptance/test_v6_acceptance.py`。

## 12. v7 路线：真实模型接入与 `llm_server` 联动对账

### 12.1 v7 目标与分工原则
打通「真实推理服务压测（本机 `llama-server` + 任意 OpenAI-compatible 云端 API）→ 逐请求 Trace → `llm_server` 无头调度模拟器回放 → Real vs Sim 对账与离线可视化」全链路，延续按特长三线零冲突并行交付（全部采用标准非 `fast` 模型）：
- **V7A（Claude Code）· 真实模型接入与 Trace 引擎**：`src/infer_bench/real_target.py`
- **V7B（Codex CLI）· `llm_server` 回放桥与对账审计**：`src/infer_bench/sim_bridge.py`、`scripts/v7_sim_parity_audit.py`
- **V7C（`pi`）· Real vs Sim 离线可视化战报**：`src/infer_bench/parity_dashboard.py`

### 12.2 v7 明确 Non-goals 与兼容红线
- **严禁破坏既有契约**：不得修改 `BenchmarkReport`（13 字段）、`ScenarioConfig`（13 字段）及 v0–v6 既有测试与 Rust/C++ 引擎行为。
- **诚实标签铁律**：实测数据必须标注 `source="measured"`，模拟回放数据必须校验并保留 `simulated=True` 与 `cost_model_version`，严禁混淆真实测量与解析模拟数值。
- **离线可测**：所有单元与验收测试必须在无 GPU、无外网环境下 100% 确定性通过。

### 12.3 V7A 真实模型接入与 Trace 契约（`real_target.py`）
- `resolve_openai_endpoint(target_url, suffix)`：规范化 OpenAI 兼容基址——当 `target_url` 去除末尾 `/` 后已以 `/v1` 结尾（如 `https://opencode.ai/zen/go/v1`、`https://api.openai.com/v1`）时直接拼 `/{suffix}`，否则拼 `/v1/{suffix}`（杜绝 `/v1/v1/...`）；探活 `/health`、`/slots` 时若末尾为 `/v1` 则回退至根基址。
- `probe_target(target_url, *, api_key=None, extra_headers=None, timeout_s=5.0) -> TargetInfo`：
  - 请求 `/models`（必需，非 2xx 或非法 JSON 抛 `RuntimeError`/`ValueError` 并脱敏 `api_key`），提取模型 ID 列表；
  - 尽力探测 `/health` 与 `llama-server` `/slots`（404/不可达时优雅降级，不阻断标准云端 OpenAI API），若 `/slots` 返回列表则识别 `runtime="llama-server"` 并填充 `slots_total` / `slots_idle`。
- `compute_file_sha256(path) -> str` 与 `LlamaServerConfig` / `LlamaServerProcess`：
  - 构建 `llama-server` 启动命令（`-m`、`--host`、`--port`、`-np`、`-c`、`-ngl`、`--cache-prompt`/`--no-cache-prompt`、`--slots`、可选 `--alias` / `--api-key`）；
  - 异步上下文管理器启动子进程、轮询 `/health` 至就绪（超时或异常退出 fail-closed 报错并回收进程），产出含模型 SHA-256 与服务参数的 `TraceProvenance`。
- `run_real_benchmark(...) -> BenchmarkTrace`：
  - 支持两种负载来源：直接传入 `ScenarioConfig`，或传入由 `dataset.py` 采样得到的 `Sequence[DatasetSample]`（透传 `system_prompt`、`prompt`、`prefix_group`）；
  - 默认 `include_usage=True`，支持可选 `temperature`（如 `0.0`）与 `cache_prompt`（`bool | None`，显式传递至请求体供 `llama-server` 控制前缀缓存对照）；
  - **TTFT 与思维链口径**：默认 `ttft_mode="first_non_empty"`——首个非空输出块（含 `delta.reasoning_content`、兜底 `delta.reasoning` 或 `delta.content`）立即记为 `ttft_ms`，同时单独记录首个非空 `delta.content` 的 `first_content_ms` 以及 `reasoning_chunks` / `content_chunks`；当显式设置 `ttft_mode="content_only"` 时仅由 `delta.content` 触发 `ttft_ms`。
  - **usage 与逐请求 Trace**：解析 `usage.prompt_tokens`、`usage.completion_tokens` 与 `usage.prompt_tokens_details.cached_tokens`（或 `timings.cache_n` 兜底）；记录精确 `arrival_offset_ms`、`tpot_ms = (last_token - first_token) / (output_tokens - 1)`（`output_tokens > 1` 时，与 `llm_server` 口径对齐）、`itl_ms`、`e2e_ms`；严格执行错误隔离硬规则并同时生成完全合规的 13 字段 `BenchmarkReport` 与 `BenchmarkTrace`（含 `write_trace` / `load_trace` JSON 读写，全量脱敏 `api_key`）。

### 12.4 V7B `llm_server` 联动桥与对账审计契约（`sim_bridge.py` + `scripts/v7_sim_parity_audit.py`）
- `trace_to_sim_requests(trace, *, default_prefix_tokens=None) -> list[dict[str, Any]]`：
  - 将 `BenchmarkTrace` 中 `ok=True` 的请求映射为 `llm_server` `RequestSpec`（`id`、`arrivalTime`、`promptTokens`、`maxNewTokens` 及可选 `prefix`）；
  - **Fail-closed 校验**：若无成功请求，或任意成功请求缺失合法正整数 `prompt_tokens` / `output_tokens`，必须抛出 `ValueError`（绝不猜测 token 数）；若 `prefix_tokens` 大于 `prompt_tokens` 须钳制或拒绝并保持满足 `1 <= tokens <= promptTokens`。
- `run_llm_server_replay(requests, *, llm_server_dir, profile="measured-m5-q4-0.5b", max_batch_size=8, prefill_chunk_size=512, max_num_batched_tokens=4096, kv_blocks=2048, block_size=16, schedulers=("continuous-batching", "fcfs"), replay_cmd=None, timeout_s=60.0) -> dict[str, SimSummarySnapshot]`：
  - 调用 `llm_server` 无状态回放 CLI（默认 `node --import tsx <llm_server_dir>/src/cli/replay.ts --input -`，支持 `replay_cmd` 注入便于离线单测），校验返回 JSON 必须含 `simulated === true` 与有效 `costModelVersion` 及策略摘要，转换为强类型 `SimSummarySnapshot` 映射。
- `build_single_parity_report(trace, sim_runs, *, title=None, rules=None) -> ParityReport`：
  - 对齐单次实测 `BenchmarkTrace` 与模拟结果（以 `continuous-batching` 为主对账对象，保留 `fcfs` 对照），计算 `makespan_ms`、`ttft_p50_ms`、`ttft_p95_ms`、`tpot_p50_ms`（使用逐请求 `tpot_ms` 分位数与 `llm_server` 同口径对齐）、`e2e_p95_ms`、`output_tokens_per_sec` 的 `ParityMetricDelta`（`rel_error_pct = (simulated - measured) / measured * 100.0`）；
  - 按 `ParityRules` 判定 `abs(rel_error_pct) <= limit`（当启用某项门禁但实测或模拟值为 `None` 或分母 `<= 0` 时 fail-closed 判失败）。
- `build_ladder_parity_report(step_traces, step_sim_runs, *, title=None, rules=None) -> ParityReport`：
  - 汇总多并发阶梯（升序）Real vs Sim 对比，定位 `measured_peak_concurrency` 与 `simulated_peak_concurrency`，量化真实饱和拐点相对模拟天花板的偏移。
- `render_parity_markdown(report, *, api_key=None) -> str` 与 `write_parity_artifacts(report, out_dir, *, api_key=None)`：写出 `parity.json` 与 `parity.md`，显式标明 `MEASURED` vs `SIMULATED` 与口径说明，全量脱敏 `api_key`。`ci_gate.py` / `infer-bench ci-gate` 亦支持直接消费 `ParityReport`（`parity.json`）产物导出 JUnit XML 与 GitHub Actions Markdown 摘要。
- `scripts/v7_sim_parity_audit.py [--json-out <path>]`：4 项离线确定性对抗审计（`missing_token_counts_fail_closed`、`simulated_label_enforcement`、`parity_math_and_gate_invariants`、`secret_redaction_audit`），退出码 `0`/`2`/`1`。

### 12.5 V7C Real vs Sim 离线可视化契约（`parity_dashboard.py`）
- `detect_parity_report(payload) -> bool` 与 `load_parity_report(path) -> ParityReport`。
- `render_parity_html(report, *, trace=None, title=None, api_key=None) -> str` 与 `write_parity_html(input_path, out_path, *, trace_path=None, title=None, api_key=None) -> Path`：
  - 单文件离线 HTML5 + 内联 `<style>` + 内联 `<svg>`，**严禁任何外链 `http(s)://` 脚本、样式或字体**；
  - 明确区分展示 `MEASURED`（真实实测）与 `SIMULATED`（`llm_server` 模拟）徽章、模型/SHA-256/cost profile 溯源卡片、门禁状态（`PASS`/`FAIL`）与失败原因；
  - `kind == "single"`：包含 Real vs Sim(CB) vs Sim(FCFS) 分组对比 SVG 柱状图与带符号相对误差表；
  - `kind == "ladder"`：包含并发阶梯 Real vs Sim 双曲线 SVG（吞吐 tok/s 与 TTFT P95 ms），高亮标出 `measured_peak_concurrency` 与 `simulated_peak_concurrency`；
  - 若提供 `trace`：额外渲染思维链 (`reasoning_chunks`) vs 正文 (`content_chunks`) 与前缀缓存命中统计卡片；
  - 全部外部文本必须 `html.escape(..., quote=True)` 防 XSS，非空 `api_key` 全文替换为 `***`。

### 12.6 v7 锁定契约
`src/infer_bench/schemas.py`（`TargetInfo` / `TraceProvenance` / `RequestTraceRecord` / `BenchmarkTrace` / `ParityMetricDelta` / `SimSummarySnapshot` / `ParityRules` / `ParityStepComparison` / `ParityReport`）与 `tests/acceptance/test_v7_acceptance.py`。

## 13. v8 路线：真机-模拟闭环校准与一键阶梯对账

### 13.1 v8 目标与分工原则
解决 v7 阶梯实测暴露的「高并发吞吐/延迟与 `llm_server` 模拟天花板偏差」问题，构建「一键多并发阶梯采集 + 前缀缓存 A/B 对照 → 无留出泄露的 Cost Model 校准拟合 → 校准前后三曲线离线战报」全自动闭环，延续按特长三线零冲突并行交付（全部采用标准非 `fast` 模型）：
- **V8A（Claude Code）· 一键并发阶梯采集与前缀缓存 A/B 对照**：`src/infer_bench/ladder_runner.py`
- **V8B（Codex CLI）· Cost Model 校准拟合器与对抗审计**：`src/infer_bench/calibrator.py`、`scripts/v8_calibration_audit.py`
- **V8C（`pi`）· 校准前后对比离线战报**：`src/infer_bench/calibration_dashboard.py`

### 13.2 v8 明确 Non-goals 与兼容红线
- **严禁破坏既有契约**：不得修改 v0–v7 既有 dataclass（`BenchmarkReport`、`ScenarioConfig`、`BenchmarkTrace`、`ParityReport` 等）与现有测试、Rust/C++ 引擎行为。
- **严禁留出集泄露（No Holdout Leakage）**：优化迭代过程中目标函数与所有中间 `run_llm_server_replay` 评估**绝对禁止**读取或运行 `holdout_concurrencies`；`holdout_concurrencies` 仅可在校准开始前（基线 `before_parity`）与参数完全冻结后（最终 `after_parity`）各评估一次。
- **诚实标签铁律**：`CalibrationReport` 必须保留非空 `measured_source` 与 `simulated_source`；`llm_server` 仅使用参数覆写时必须保持 `simulated=True` 且 `costModelVersion` 诚实标注 `+override`，严禁伪造未实测数值或篡改历史基线。
- **离线可测**：所有单元、验收与红队审计测试必须在无 GPU、无外网环境下 100% 确定性通过。

### 13.3 V8A 一键并发阶梯采集与前缀缓存对照契约（`ladder_runner.py`）
- `parse_ladder_concurrencies(raw) -> list[int]`：同时接受逗号分隔字符串（如 `"8,1,4,2"`）或整数序列，校验非空、无重复、全部为严格正整数（拒绝 `bool`/浮点/`<= 0`），返回升序列表 `[1, 2, 4, 8]`。
- `run_concurrency_ladder(...) -> LadderManifest`：
  - 支持远程目标（`target_url`）或托管本机 `llama-server`（`llama_config`），二者必须**互斥且二选一**（同为 `None` 或同非 `None` 时抛出 `ValueError`）；
  - 严禁原地修改输入 `ScenarioConfig`（每次按阶梯克隆并覆写 `max_concurrency = c`），支持透传 `DatasetSample` 序列、`temperature` 与 `cache_prompt`；
  - 将每档原始报告与 Trace 落盘至 `<out_dir>/steps/c<c>_report.json` 与 `<out_dir>/steps/c<c>_trace.json`，写出 `<out_dir>/manifest.json`（`LadderManifest`），全部产物对非空 `api_key` 执行全文 `***` 脱敏。
- `write_ladder_manifest` / `load_ladder_manifest` / `load_ladder_traces`：支持 `manifest.json` 读写校验，并基于 `manifest`（解析相对或绝对 `trace_path`）还原 `{concurrency: BenchmarkTrace}` 字典（缺失或损坏时 fail-closed）。
- `run_prefix_cache_ab(...) -> PrefixCacheComparison`：在同一目标与负载下依次执行 `cache_prompt=False`（cold）与 `cache_prompt=True`（warm）两轮实测，落盘 `cold_trace.json`、`warm_trace.json` 与 `prefix_cache_ab.json`，计算 `ttft_p50_speedup`、`ttft_p50_reduction_pct`、`warm_cached_tokens_total`、`warm_prompt_tokens_total` 与 `warm_cache_hit_rate` 并全程脱敏 `api_key`。

### 13.4 V8B Cost Model 校准拟合与对抗审计契约（`calibrator.py` + `scripts/v8_calibration_audit.py`）
- `split_fit_holdout_concurrencies(concurrencies, *, holdout_concurrencies=None) -> tuple[list[int], list[int]]`：
  - 校验 `concurrencies` 为非空、无重复正整数并按升序规范化；
  - 当 `holdout_concurrencies is None` 且阶梯数 `>= 4` 时，确定性选取内部偶位索引并发（`[sorted_c[i] for i in range(1, len(sorted_c) - 1, 2)]`，如 `[1,2,4,8,16]` → fit `[1,4,16]` / holdout `[2,8]`）；阶梯数 `< 4` 时 `holdout=[]`；
  - 显式传入 `holdout_concurrencies` 时校验非重复、全为正整数、为 `concurrencies` 真子集且保留至少 1 个 `fit` 并发，否则抛出 `ValueError`。
- `score_parity_report(parity, *, concurrencies=None, objective_metrics=DEFAULT_OBJECTIVE_METRICS) -> CalibrationMetricScore`：计算指定并发子集与目标指标上的平均绝对相对误差（`fit_mape_pct`）与最大绝对误差（`max_abs_err_pct`）；若对应步长/指标缺失或 `rel_error_pct` 为 `None`/非有限值，fail-closed 抛出 `ValueError`。
- `calibrate_cost_model(...) -> CalibrationReport`：
  - 严格校验 `base_cost`（键必须在 `ALLOWED_COST_KEYS` 中且值为有限正/非负数，拒绝 `bool`/`NaN`/`inf`/负值及零值受限参数）；校验 `tunable_params` 非空且均在 `base_cost` 与 `ALLOWED_COST_KEYS` 中；
  - **基线评估**：用 `base_cost` 对全量阶梯做一次 `before_parity` 评估并分别计算 `fit_mape_pct` 与 `holdout_mape_pct`；
  - **纯 Fit 集坐标搜索/数值优化**：仅在 `fit_concurrencies` 上调用 `run_llm_server_replay(..., cost_overrides=candidate)` 与 `build_ladder_parity_report` 寻优（**严禁在迭代过程中传入或触碰 `holdout_concurrencies`**），支持 `max_evaluations` 预算控制；
  - **冻结后终评**：锁定最优 `calibrated_cost` 后对全量阶梯计算 `after_parity` 与 `after_score`（含独立的 `holdout_mape_pct`），生成 `param_changes` 与可直接粘贴进 `llm_server/src/core/cost-profiles.ts` 的 `ts_profile_snippet`；若配置了 `rules`（`ParityRules`），按 `after_parity.passed` 判定最终 `passed`。
- `render_calibration_markdown` 与 `write_calibration_artifacts`：写出 `calibration.json` 与 `calibration.md` 并对非空 `api_key` 全文脱敏。
- `scripts/v8_calibration_audit.py [--json-out <path>]`：4 项离线确定性对抗审计（`invalid_cost_bounds_fail_closed`、`holdout_isolation_no_leakage`、`simulated_label_and_monotonic_fit_invariants`、`secret_redaction_audit`），退出码 `0`/`2`/`1`。

### 13.5 V8C 校准前后对比离线战报契约（`calibration_dashboard.py`）
- `detect_calibration_report(payload) -> bool` 与 `load_calibration_report(path) -> CalibrationReport`：精确识别 `CalibrationReport`（必须含非空 `base_profile`、`calibrated_profile_id`、`ts_profile_snippet`、`before_parity`、`after_parity` 且区分于 `ParityReport`/`BenchmarkReport`/`SuiteReport`/`SweepReport`）。
- `render_calibration_html(report, *, title=None, api_key=None) -> str` 与 `write_calibration_html(input_path, out_path, *, title=None, api_key=None) -> Path`：
  - 单文件离线 HTML5 + 内联 `<style>` + 内联 `<svg>`，**严禁任何外链 `http(s)://` 脚本、样式或字体**；
  - 明确展示 `MEASURED` vs `SIMULATED`、`Before` vs `After`、以及每个并发阶梯的 `Fit` / `Holdout` 角色徽章，展示 `fit_mape_pct`、`holdout_mape_pct`、`max_abs_err_pct` 与门禁状态；
  - 内联 SVG 图表：并发阶梯吞吐（tok/s）与 TTFT P95（ms）的 `MEASURED` / `Before` / `After` 三曲线对比，以及各并发误差收敛对比柱状图；
  - 展示参数变化明细表（`before` / `after` / `rel_change_pct`）与可复制的 `ts_profile_snippet` 代码块；
  - 全部外部文本必须 `html.escape(..., quote=True)` 防 XSS，非空 `api_key` 全文替换为 `***`。

### 13.6 v8 锁定契约
`src/infer_bench/schemas.py`（`LadderStepEntry` / `LadderManifest` / `PrefixCacheComparison` / `CalibrationParamChange` / `CalibrationMetricScore` / `CalibrationReport`）与 `tests/acceptance/test_v8_acceptance.py`。

### 13.7 v8 总装 CLI 契约
- `infer-bench parity-ladder --manifest <manifest.json> --llm-server-dir <dir> --out-dir <dir> [--profile] [--max-batch] [--prefill-chunk] [--max-batched-tokens] [--kv-blocks] [--block-size] [--default-prefix-tokens] [--title] [--html-out] [--api-key] [--max-*-err-pct]`：经 `load_ladder_traces` 读取全部阶梯 Trace、逐档回放并构建 `ParityReport`，写出 `parity.json`/`parity.md` 与可选 `parity.html`；退出码 `0`（PASS）/ `2`（FAIL）/ `1`（参数或运行时错误，单行 stderr）。
- `infer-bench calibrate --manifest <manifest.json> --llm-server-dir <dir> --out-dir <dir> (--base-cost <file.json> | --base-cost-json <json>) [--base-profile] [--calibrated-profile-id] [--holdout c1,c2] [--tunable-param ...] [--objective-metric ...] [--max-evaluations] [--max-batch] [--prefill-chunk] [--max-batched-tokens] [--kv-blocks] [--block-size] [--title] [--html-out] [--api-key] [--max-*-err-pct]`：调用 `calibrate_cost_model` 写出 `calibration.json`/`calibration.md` 与可选 `calibration.html`；`--base-cost` 与 `--base-cost-json` 必须二选一；退出码 `0` / `2` / `1`。
- `infer-bench report` 自动识别 `CalibrationReport`（`detect_calibration_report`）并路由至 `write_calibration_html`；传入 `--trace` 搭配校准 JSON 必须 fail-closed 报错（退出码 `1`）。
