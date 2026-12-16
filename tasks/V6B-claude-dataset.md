# V6B · 真实 LLM 负载数据集与思维链解析器（Claude Code 专属任务单）

## 1. 目标与边界
实现 `SPEC.md` §11.3 的真实推理数据集加载、分桶统计、确定性采样（含共享前缀注入）以及 DeepSeek/OpenAI SSE 思维链（`reasoning_content` / `content`）拆分工具，为真实线上压测与前缀缓存基准提供干净可靠的数据层。

**允许修改的文件（仅限以下 2 个文件）**：
- `src/infer_bench/dataset.py`
- `tests/unit/test_v6_dataset.py`（新建，文件顶部必须标注 `pytestmark = pytest.mark.v6_dataset`）

**严禁修改（锁定文件与其它并行线文件）**：
- `SPEC.md`、`AGENTS.md`、`pyproject.toml`、`src/infer_bench/schemas.py`、`src/infer_bench/cli.py`
- `tests/acceptance/**`
- `src/infer_bench/dashboard.py`、`src/infer_bench/ci_gate.py`、`scripts/v6_e2e_redteam.py`

## 2. 必须实现的公开接口（`src/infer_bench/dataset.py`）
1. `classify_length_bucket(char_len: int, *, short_max: int = 256, medium_max: int = 1024) -> Literal["short", "medium", "long"]`
   - 校验 `char_len` 为非负整数（拒绝 `bool`）、`0 < short_max < medium_max`（否则抛出 `ValueError`）。
   - `<= short_max` → `"short"`，`<= medium_max` → `"medium"`，其余 → `"long"`。
2. `load_jsonl_dataset(path: str | Path, *, short_max: int = 256, medium_max: int = 1024, skip_invalid: bool = False) -> tuple[list[DatasetSample], DatasetSummary]`
   - 按行读取 UTF-8 JSONL，忽略纯空白行；兼容 3 种常见格式：
     - **OpenAI Chat**（`messages` 列表）：提取首条 `role=="system"` 为 `system_prompt`，提取 `role=="user"` 的文本内容（同时支持 `content` 为字符串或 `[{"type": "text", "text": "..."}]` 多模态块列表拼接），`source_format="openai"`；
     - **ShareGPT**（`conversations` 列表）：映射 `from=="system"` 到 `system_prompt`，`from in ("human", "user")` 到 `prompt`，`source_format="sharegpt"`；
     - **纯 prompt**（含 `"prompt"` 字段，可选 `"system"` / `"system_prompt"`）：`source_format="prompt"`。
   - `sample_id` 优先取记录中的非空 `"id"`，否则取 `f"line-{line_no}"`（1-based 物理行号）。
   - 畸形 JSON、非 dict、未知格式或缺失非空用户 prompt 时：
     - `skip_invalid=False`：立即抛出包含行号的 `ValueError`；
     - `skip_invalid=True`：计入 `skipped_lines` 并继续。
   - 若最终 `valid_samples == 0`，必须 fail-closed 抛出 `ValueError`。
   - 返回 `(samples, DatasetSummary)`，`bucket_counts` 始终包含 `{"short": ..., "medium": ..., "long": ...}`，`mean_prompt_chars` 为有效样本平均字符长。
3. `sample_dataset(samples: Sequence[DatasetSample], *, count: int, seed: int = 42, bucket: LengthBucket | None = None, shared_prefix_ratio: float = 0.0, shared_prefix: str = "") -> list[DatasetSample]`
   - 使用局部 `random.Random(seed)`（绝不修改全局 RNG 状态）实现完全确定性采样。
   - 校验 `count >= 1`（拒绝 `bool`）、`0.0 <= shared_prefix_ratio <= 1.0`（有限数）、`bucket in (None, "short", "medium", "long")`，以及过滤后样本池非空（否则 `ValueError`）。
   - 支持 `count > len(pool)` 时确定性补齐；按 `round(count * shared_prefix_ratio)` 选出共享前缀样本，在其 `prompt` 前拼接 `shared_prefix`（若非空）并置 `prefix_group="shared"`、其余置 `prefix_group="unique"`，同步更新 `char_len` 与 `bucket`，**严禁原地修改输入列表中的 `DatasetSample` 实例**。
4. `extract_reasoning_split(chunks: Iterable[dict[str, Any]]) -> ReasoningSplit`
   - 遍历 SSE 解析后的 chunk dict，提取 `choices[0].delta` 中的 `reasoning_content`（若缺失或为 `None` 则回退检查 `reasoning`）与 `content`，分别拼接并统计非空字符串块数（`reasoning_chunks` / `content_chunks`）。
   - 安全容错：空 `choices`、缺失 `delta`、`None` 字段、仅含 `usage` 的尾块或非 dict 项不崩溃。

## 3. 自验证与交卷要求（Verification-First）
完成后必须在当前分支独立提交（**不要合并到 `main`**），并在最后汇报中贴出以下全部命令与原始输出：
```bash
uv run --no-sync ruff check .
uv run --no-sync pytest -m v6_dataset -v
INFER_BENCH_RUST_BIN=/Users/yunni/Projects/infer-bench/engines/rust/target/release/infer-bench-rs \
INFER_BENCH_CPP_BIN=/Users/yunni/Projects/infer-bench/engines/cpp/build/infer-bench-cpp \
uv run --no-sync pytest -q -m "not v6_dashboard and not v6_ci_gate" -W error::DeprecationWarning -W error::ResourceWarning
git status --short
git diff --stat
```
