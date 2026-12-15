# V3A · Rust 引擎真实推理服务适配（`pi` / DS 4.1）

## 1. 任务目标
在 `engines/rust/` 中实现 SPEC §8（v3）真实推理服务适配特性：`warmup_requests`、`include_usage`、`extra_headers` 与非 2xx HTTP 状态优先级硬规则，并保证 Release 编译与所有 Rust 契约测试、`v3_rust` 验收测试全绿。

## 2. 严格文件边界
- **允许修改 / 新增**：仅限 `engines/rust/**`。
- **严禁修改**：`engines/rust/` 之外的任何文件（`src/**`、`engines/cpp/**`、`scripts/**`、`tests/**`、`scenarios/**`、`SPEC.md`、`AGENTS.md`）。

## 3. 接口契约与必防陷阱
1. **`ScenarioConfig` YAML 扩展（`engines/rust/src/scenario.rs`）**：
   - `warmup_requests: usize`（默认 `0`）：必须为非负整数，拒绝 `bool`、小数或负数。
   - `include_usage: bool`（默认 `false`）：严格布尔值，拒绝整数或字符串。
   - `extra_headers: BTreeMap<String, String>`（默认空）：YAML 扁平 `string -> string` 映射（兼容 `null` 视为空映射）；键须非空且非纯空白，键值均不得含 `\r` / `\n`，值必须为字符串。
   - 新增 `generate_warmup_prompts(&ScenarioConfig)`（可使用独立种子与 `"warmup-..."` 前缀），绝不可扰动原有 `generate_prompts` 的输出。
2. **预热、请求体与请求头（`engines/rust/src/runner.rs`）**：
   - `extra_headers` 附加到每次预热与正式请求；若传入 `--api-key`，则 `Authorization: Bearer <key>` 优先生效（覆盖 `extra_headers` 中大小写任意的 `Authorization`）。校验不合法头字段时在 `RequestPlan::new` 阶段直接报错返回非 0 退出码。
   - 当 `include_usage == true` 时，请求 JSON 附带 `"stream_options":{"include_usage":true}`；为 `false` 时省略 `stream_options`。
   - 若 `warmup_requests > 0`：在正式计时 `Instant::now()` 之前，按 `max_concurrency` 并发跑完所有预热请求并**完全丢弃**其结果、错误与耗时，不得计入 `BenchmarkReport`。
3. **Usage 解析与非 2xx 优先级（`engines/rust/src/sse.rs` & `runner.rs`）**：
   - 非 2xx HTTP 状态码（如 `429`、`500`、`503`）必须直接返回 `http_<status>`，绝不读取或解析响应体中的 `[DONE]`。
   - 在 2xx SSE 流中，若有效 JSON 帧含非 `null` 的 `"usage"` 字段，必须校验其为 JSON Object；若 `"usage.completion_tokens"` 存在且非 `null`，必须为非负整数（拒绝 `bool`、浮点、负数、字符串），否则判为 `invalid_payload`。
   - 仅当流以 `data: [DONE]` 成功结束且观测到合法 `usage.completion_tokens` 时，取最后一个合法值作为 `output_tokens`；否则回退为有效 `delta.content` chunk 数。仅含 `usage` 且 `choices: []` 的帧不触发 TTFT/ITL。
4. **单测与发布二进制**：
   - 在 `engines/rust/` 中补充 v3 单元测试与 `engine_contract.rs` 集成测试，并重新编译 Release 二进制 `engines/rust/target/release/infer-bench-rs`。

## 4. 机检验收命令（全部通过方可交卷）
```bash
cargo test --manifest-path engines/rust/Cargo.toml
cargo build --release --manifest-path engines/rust/Cargo.toml
uv run --no-sync pytest -m v3_rust -v
```

## 5. 交卷汇报
提交到分支 `feat/v3-rust-real-target`，并严格按 `AGENTS.md` 第 6 条汇报 4 块内容。
