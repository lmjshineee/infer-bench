---
description: Core security, fail-closed, lifecycle, and multi-engine hardening invariants for infer-bench.
---

# infer-bench Engineering Hardening Rules

1. **脱敏先于序列化**：所有可能含密钥的报告、HTML、Trace 与错误信息，必须在 JSON/HTML 序列化**前**完成结构化脱敏，覆盖原文、JSON 转义与 HTML 转义；含凭证配置及临时文件强制 `0600` + 原子写 + `O_NOFOLLOW` 拒符号链接。
2. **数值与门禁 Fail-Closed**：所有浮点输入、阈值与指标必须校验 `isfinite`（`NaN`/`Inf` 直接拒收或判失败）；门禁结果 `passed=False` 且明细为空时必须合成失败项；空步骤或步数不一致的 manifest/replay 直接拒绝。
3. **路径、协议与头注入拦截**：动态输出路径做白名单字符校验并用 `resolve().is_relative_to(base)` 验边界；目标 URL 仅允许 `http`/`https`；HTTP Header 与 API Key 严格拒绝 `CR`/`LF`/`NUL`。
4. **有界缓冲与子进程生命周期闭环**：SSE 行缓冲与内存 prefix cache 设硬上限；外部引擎/子进程调用必须带安全超时上限；受管守护进程须先校验端口可用性、保留 `stderr` 尾部诊断并在 `BaseException`/取消路径确保清理。
5. **跨语言多引擎确定性契约**：Python / Rust / C++ 引擎的 PRNG（统一 `SplitMix64`）、计时边界（排除 teardown）、空 200 响应判 `incomplete_stream`、禁用 `Expect: 100-continue` 与错误分类必须保持一致并由跨引擎测试锁定。
6. **CLI 与上下游闭环**：透传 profile headers、规范化尾部 `/v1`、保持上下游 JSON 契约直通（如 `compare --json-out` → `ci-gate`），并在 `cli.main()` 顶层兜底输出单行脱敏错误。
