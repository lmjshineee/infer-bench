# V3B · C++20 引擎真实推理服务适配（Claude Code）

## 1. 任务目标
在 `engines/cpp/` 中实现 SPEC §8（v3）真实推理服务适配特性：`warmup_requests`、`include_usage`、`extra_headers` 与非 2xx HTTP 状态优先级修复，并保证 ASan/UBSan 单测、Release 编译及 `v3_cpp` 验收测试全绿。

## 2. 严格文件边界
- **允许修改 / 新增**：仅限 `engines/cpp/**`。
- **严禁修改**：`engines/cpp/` 之外的任何文件（`src/**`、`engines/rust/**`、`scripts/**`、`tests/**`、`scenarios/**`、`SPEC.md`、`AGENTS.md`）。

## 3. 接口契约与必防陷阱
1. **手写 YAML 解析器扩展（`engines/cpp/src/scenario.hpp` & `scenario.cpp`）**：
   - `warmup_requests`（`long long` / `int`，默认 `0`）：必须为非负整数，拒绝 `bool`、小数或负数。
   - `include_usage`（`bool`，默认 `false`）：严格布尔值（`true`/`false`），拒绝整数或字符串。
   - `extra_headers`（`std::map<std::string, std::string>`，默认空）：支持 YAML 行内 `{}`、`null`/空值以及 2 空格缩进的块级 `key: value` 映射；键须非空，值必须为字符串（注意带引号或不带引号的标量），且键值均严禁包含 `\r` 或 `\n`。
   - 新增 `generate_warmup_prompts(const ScenarioConfig&)`（使用独立种子与 `"warmup-..."` 前缀），不得影响 `generate_prompts`。
2. **极易踩坑：`finish_transfer` HTTP 状态优先级（`engines/cpp/src/runner.cpp`）**：
   - 当前 `finish_transfer` 先判断 `transfer.done_seen` 再判断非 2xx `status`！**必须修复为先检查非 2xx HTTP 状态**（`status > 0 && !(status >= 200 && status < 300)` 直接返回 `http_<status>`，且丢弃任何延迟样本），否则服务端返回 `429` + `data: [DONE]\n\n` 会被误判为成功！
3. **预热、请求头与请求体（`engines/cpp/src/runner.cpp`）**：
   - `extra_headers` 通过 `curl_slist` 注入每次请求；若传入 `--api-key`，`Authorization: Bearer <key>` 必须优先生效（忽略大小写替换 `extra_headers` 中的 `Authorization`）。
   - `include_usage == true` 时请求 JSON 附带 `"stream_options":{"include_usage":true}`；为 `false` 时省略。
   - `warmup_requests > 0` 时：在 `Clock::now()` 正式计时之前，复用现有分片并发跑完所有预热请求并彻底丢弃结果、错误与耗时。
4. **Usage 提取与校验（`engines/cpp/src/sse.hpp` / `sse.cpp` / `runner.cpp`）**：
   - 若有效 JSON 帧含非 `null` 的 `"usage"` 字段，校验其为 JSON Object；若 `"usage.completion_tokens"` 存在且非 `null`，校验其为非负整数（拒绝 `bool`、小数、负数、字符串），否则设 `Transfer::LocalError::InvalidPayload` 并中止传输。
   - 若请求以 `[DONE]` 成功结束且观测到合法 `usage.completion_tokens`，取最后一个合法值作为 `record.output_tokens`，否则回退为有效 `delta.content` token 数。仅含 `usage` 且 `choices: []` 的帧不触发 TTFT/ITL。
5. **ASan/UBSan 单测与 Release 构建**：
   - 在 `engines/cpp/tests/test_main.cpp` 中补充 YAML `extra_headers`/布尔校验、`usage` 解析与异常拒绝单测，确保 ASan + UBSan 零报错，并产出 Release 二进制 `engines/cpp/build/infer-bench-cpp`。

## 4. 机检验收命令（全部通过方可交卷）
```bash
make -C engines/cpp test
make -C engines/cpp
uv run --no-sync pytest -m v3_cpp -v
```

## 5. 交卷汇报
提交到分支 `feat/v3-cpp-real-target`，并严格按 `AGENTS.md` 第 6 条汇报 4 块内容。
