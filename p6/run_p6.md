# P6 运行与复现手册（run_p6.md）

> **当前状态（E0–E7、E9 已完成；E8 默认关闭）**：最后教师调用时间为 2026-12-18T20:10:56.394Z，最小调用时间为 2026-12-18T17:55:24.724Z。所有教师调用已结束，当前无需也不会再调用 API；E6、E7、E9 及本手册均为离线步骤（0 tokens）。本文件不含任何 API key。

## 1. 环境、目录与冻结口径

- 工作目录：仓库根目录（即含 `data/`、`p6/`、方案文档和 `try_api.py` 的目录）。所有命令都在根目录执行，例如 `node p6/scripts/analyze_e9.mjs`。
- 运行时：Node.js ESM；本工作区实测 Node.js v24.14.0。Windows PowerShell 5.1 与 Linux 均可直接运行 Node 命令；PowerShell 5.1 查看 UTF-8 中文请用 `-Encoding UTF8` 或 Node/编辑器。
- 环境变量（仅实时 API 阶段需要）：
  - `TEACHER_API_KEY`：教师 API key；**不要写入仓库、日志、文档或缓存**。`p6/scripts/lib.mjs` 在未设置时可能回退读取根目录 `try_api.py` 中的 key；根目录 `try_api.py` 目前含明文 key，建议立即轮换，并优先使用环境变量。
  - `TEACHER_BASE_URL`：默认 `https://maas.bit.edu.cn/v1`。
  - `PROBE_MAX_TOKENS`、`PROBE_EXTRA_PARAMS`：仅 E1 模型探测脚本使用，最终流程不需要。
- 冻结数据与随机种子：
  - 输入仅 `data/2_train.json`（官方 20,000 条 pair 记录）；`p6/scripts/prepare_dataset.mjs` 使用种子 `p6-split-v1-2026`，按 `group_id` 分层 70/15/15 生成 train/val/holdout（16,800/3,600/3,600 篇唯一文本）。
  - 工作区不存在测试集；P6 只消费 train 与 val，**E3/E4/E5 从未使用 holdout 或测试集**；E7 读取 `texts.jsonl` 时丢弃 holdout 行，未做 holdout 统计。
  - 抽样脚本 `make_samples.mjs` 种子：E1=2026、E2=2027、E3=2026、E5=2028；E4 使用全 train（G1 启用语言），非抽样。
- 冻结教师配置：见 `p6/config/teacher_config.json`、`p6/teacher_gate.json`、`p6/config/prompts.json`、`p6/config/attribute_gate.json`。
  - 模型 alias：`deepseek-v4.1-flash`；API 返回部署名 `deepseek-v4.1-flash-1214-w4a8-ascend`（预期行为，不是模型不一致）。
  - 最终 prompt：`TP1`（E2/E3/E4；`TP1` 含官方 `language` 字段，因此 `prompt_sha` 按语言不同）；E5 为 `TP_ATTR`；E1/E2 的 `TP0` 仅用于试跑/选择。
  - 参数：temperature=0.7，top_p=0.95，E4/E3 `max_tokens=16`，E5 `max_tokens=120`，`chat_template_kwargs.enable_thinking=false`；E3/E4 每篇 k=10，E5 每篇 k=3（最多 2 次额外重试）。
  - Prompt sha：TP1 = Greek `cfac39a1…`、Arabic `3fba2799…`、Classical Chinese `de20e052…`、Latin `adc8dee7…`；E5 各语言 TP_ATTR 与 `p6/config/teacher_config.json`/`p6/audit/e9_audit.json` 中冻结值一致；`TP0` 为 `d7a8654a…`。完整哈希见 `p6/config/teacher_config.json` 与 `p6/audit/e9_audit.json`。

目录约定（详见 `p6/README.md`）：

| 路径 | 内容 |
|---|---|
| `p6/README.md` | 目录、文件与当前状态速览（先读） |
| `p6/scripts/` | 全部 `.mjs` 脚本；命令从仓库根目录运行，如 `node p6/scripts/analyze_e9.mjs` |
| `p6/config/` | 冻结模型/prompt/哈希/阈值配置 |
| `p6/data/texts.jsonl`、`groups.jsonl`、`split.json` | 唯一文本索引、组索引与本地 split（只读输入） |
| `p6/data/samples/sample_e{1,2,3,4,5}.json`、`sample_e5_gated.json` | E1–E5 冻结抽样/门控样本 |
| `p6/cache/<cache-dir>/<language>.jsonl` | 每次 API 调用一行追加的原始调用缓存（10 个目录、32 个分片） |
| `p6/analysis/` | E1–E9 分析明细、报告与辅助结果 |
| `p6/audit/` | 合并缓存、逐调用账本、预算汇总、E9 审计 JSON、artifact manifest |
| `p6/progress/*.progress.json` | 各阶段断点续跑进度快照 |
| `p6/logs/` | 已保存的 E4/E5 运行日志（E1–E3 未保留完整 stdout） |

> Git 协作提示：`p6/.gitignore` 默认排除超大原始文件（`cache/`、`audit/teacher_cache.jsonl`、`audit/token_ledger.csv`）；如需一并共享，请用 Git LFS 或网盘，并保留 `p6/audit/artifact_manifest.csv` 供校验。

## 2. 当前预算与账本（最终值）

| 逻辑阶段 | 调用数 | 实际 tokens | 阶段上限 tokens | 说明 |
|---|---:|---:|---:|---|
| E1 | 2,505 | 1,207,844 | 2,500,000 | 含模型探测、prompt_sha bug 重跑、失败重试与 debug 归档 |
| E2 | 4,000 | 1,949,690 | 6,000,000 | TP0 + TP1 各 2,000 次，dev train 400 篇 |
| E3 | 12,000 | 5,823,860 | 10,000,000 | val 1,200 篇 × 10 次 |
| E4 | 126,000 | 63,250,790 | 120,000,000 | train 12,600 篇 × 10 次（3 个启用语言） |
| E5 | 2,702 | 1,657,857 | 4,000,000 | 900 篇 × 3 次 base + 2 次 extra |
| **合计** | **147,207** | **73,890,041** | 硬上限 150,000,000 | 已用 **49.26%**；剩余 **76,109,959** |

- 预留 7,500,000 tokens；剩余阶段预算 68,609,959 tokens（`73,890,041 + 68,609,959 + 7,500,000 = 150,000,000`）。
- 所有阶段均在各自上限与硬上限内；没有调用后超支；未花完的额度不强行消耗。
- 最终账本：`p6/audit/token_ledger.csv`（147,207 行 + header）、`p6/audit/token_summary.json`（阶段/目录/用途汇总与预算检查）。
- `usage_estimated=0`：所有行的 accounted tokens 均来自 API usage；HTTP 异常 0 行；解析失败 62 行（E1 59、E5 3），全部保留并计费。

## 3. 从零复现的命令顺序（仅作复现参考）

> **警告**：当前工作区已完成全部阶段，**不要重跑 API 或数据准备脚本**。`prepare_dataset.mjs`/`make_samples.mjs` 会重写冻结划分与抽样，`prepare_e4_sample.mjs` 会重写 E4/E5 样本，`run_phase.mjs` 会产生新的 API 调用并改变预算与审计断言。已有缓存时，离线聚合脚本足以重建全部最终结果。以下命令按 `progress/*.progress.json`、冻结配置和阶段上限重建；历史运行中的并发/上限参数未写入 progress，故并发与上限按方案默认/阶段上限给出，`run-id` 取自缓存行。

1. **离线数据与样本准备（已完成）**：
   ```powershell
   node p6/scripts/prepare_dataset.mjs
   node p6/scripts/make_samples.mjs
   ```
   输出 `p6/data/{texts.jsonl,groups.jsonl,split.json}` 与 `p6/data/samples/sample_e{1,2,3,5}.json`。E0 合规记录为人工整理（`p6/compliance_record.md`），无命令。

2. **E1 试跑（已完成）**：
   ```powershell
   node p6/scripts/run_phase.mjs --phase E1_pilot --cache-dir E1_pilot --sample p6/data/samples/sample_e1.json --model deepseek-v4.1-flash --prompt TP0 --k 5 --phase-cap 2500000 --total-cap 150000000 --budget-group E1_pilot --concurrency 20 --run-id p6-run
   node p6/scripts/analyze_e1.mjs
   ```
   - E1 还包含归档的探索/调试缓存目录：`E1_model_probe`（`probe_models.mjs`，另测 7 个候选模型）、`E1_pilot_prompt_sha_bug`、`E1_pilot_failed_reasoning_max16`、`E1_debug_extra_prompt_sha_bug`。它们保留在缓存并计入 E9 账本与预算（合计仍为 2,505 次 / 1,207,844 tokens），不属于最终 E2–E5 方法；**不要删除或修剪这些分片**，否则 E9 计数与合并缓存会变化。
   - `node p6/scripts/api_probe.mjs` 仅用于连通性检查，非必需。

3. **E2 Prompt 选择（已完成，冻结配置）**：
   ```powershell
   node p6/scripts/run_phase.mjs --phase E2_dev --cache-dir E2_dev__deepseek-v4.1-flash__TP0 --sample p6/data/samples/sample_e2.json --model deepseek-v4.1-flash --prompt TP0 --k 5 --phase-cap 6000000 --total-cap 150000000 --budget-group E2_dev --concurrency 20 --run-id p6-run
   node p6/scripts/run_phase.mjs --phase E2_dev --cache-dir E2_dev__deepseek-v4.1-flash__TP1 --sample p6/data/samples/sample_e2.json --model deepseek-v4.1-flash --prompt TP1 --k 5 --phase-cap 6000000 --total-cap 150000000 --budget-group E2_dev --concurrency 20 --run-id p6-run
   node p6/scripts/analyze_e2.mjs
   ```
   - 两个候选必须使用各自的 `--cache-dir`，且都用 `--budget-group E2_dev`（脚本用前缀匹配 `E2_dev__*` 统计共享阶段预算）。
   - `analyze_e2.mjs` 写出 `p6/config/teacher_config.json`、`analysis/prompt_selection.csv`、`prompt_selection_full.json`；选中 TP1。

4. **E3 教师验证与 G1（已完成）**：
   ```powershell
   node p6/scripts/run_phase.mjs --phase E3_teacher_val --cache-dir E3_teacher_val --sample p6/data/samples/sample_e3.json --model deepseek-v4.1-flash --prompt TP1 --k 10 --phase-cap 10000000 --total-cap 150000000 --budget-group E3_teacher_val --concurrency 20 --run-id p6-run
   node p6/scripts/analyze_e3.mjs
   ```
   - 顶层输出 `teacher_validation_report.md`、`teacher_validation.csv`、`teacher_val_predictions.csv`、`teacher_gate.json` 等；完整 JSON 在 `p6/analysis/teacher_validation_full.json`。
   - E3 仅使用 `split=val` 的 1,200 篇（每语言 300 = 150 HWT + 150 LGT，150 组/语言）。

5. **E4/E5 样本门控（已完成）**：
   ```powershell
   node p6/scripts/prepare_e4_sample.mjs
   ```
   - 必须在 `analyze_e3.mjs` 之后运行：读取最终 `teacher_gate.json`，生成 `sample_e4.json`（3 个 `soft_label_enabled` 语言的 train 12,600 篇）与 `sample_e5_gated.json`（满足 G1 且教师 macro-F1≥0.75 的 900 篇）。

6. **E4 全训练集软标签（已完成）**：
   ```powershell
   node p6/scripts/run_phase.mjs --phase E4 --cache-dir E4 --sample p6/data/samples/sample_e4.json --model deepseek-v4.1-flash --prompt TP1 --k 10 --phase-cap 120000000 --total-cap 150000000 --budget-group E4 --concurrency 20 --run-id p6-e4
   node p6/scripts/analyze_e4.mjs
   ```
   - 仅 train、仅 Greek/Classical Chinese/Latin；Arabic（Tier C）未进入 E4。E4 运行日志见 `p6/logs/E4_run.log`。
   - 输出 `teacher_soft_labels.csv`（12,600 行 + header）、`teacher_e4_quality_report.md`，以及 `p6/analysis/teacher_e4_quality_full.json` 等 analysis 文件。

7. **E5 属性可行性（已完成，全部未通过属性门）**：
   ```powershell
   node p6/scripts/run_phase.mjs --phase E5 --cache-dir E5 --sample p6/data/samples/sample_e5_gated.json --model deepseek-v4.1-flash --prompt TP_ATTR --k 3 --phase-cap 4000000 --total-cap 150000000 --budget-group E5 --max-extra 2 --concurrency 20 --run-id p6-e5
   node p6/scripts/analyze_e5.mjs
   ```
   - E5 日志见 `p6/logs/E5_run.log`。3 次 base 解析失败后对同一篇文本追加 2 次 extra（`sample_idx=3,4`），总调用 2,702；失败行保留，该文本在 `teacher_attributes.csv` 中为 `low_n`。
   - 输出 `teacher_attributes.csv`、`analysis/attribute_validation*`，更新 `teacher_gate.json` 的属性门字段，并同步 E3 报告/预测的 Tier 与属性状态。

8. **离线分析（不调用 API；按此顺序聚合后 E9 最后运行）**：
   ```powershell
   node p6/scripts/analyze_e1.mjs
   node p6/scripts/analyze_e2.mjs
   node p6/scripts/analyze_e3.mjs
   node p6/scripts/analyze_e4.mjs
   node p6/scripts/analyze_e5.mjs
   node p6/scripts/analyze_e6.mjs
   node p6/scripts/analyze_e7.mjs
   node p6/scripts/analyze_e9.mjs
   ```
   - `analyze_e6.mjs`：E6 稳定性/采样曲线/置信度/组内排序（只读缓存、软标签与验证预测）。
   - `analyze_e7.mjs`：E7 OOD/错误/Gate 切片；B0 互补性因缺少 B0 预测与 `vocab.json` 阻塞（见 `analysis/e7_pending_b0.json`）。
   - `analyze_e9.mjs`：合并缓存 + 账本 + token_summary + 审计 JSON + manifest。默认在合并缓存字节/行数与分片一致时复用；`node p6/scripts/analyze_e9.mjs --force` 强制重建合并缓存。E9 内部断言当前最终计数（147,207 行 / 73,890,041 tokens、32 分片、E3/E4/E5 覆盖与 prompt 哈希等）；若未来新增调用，这些断言会失败，必须连同审计口径一起更新，不能静默削弱泄漏检查。
   - E8（KD-X 测试时教师）**默认关闭，当前未实现/未运行**；P6 未产生任何测试时调用或 `teacher_test_log.jsonl`。

9. **仅改文档/报告后的刷新**：
   - 不要重跑 `prepare_dataset`、`make_samples`、`prepare_e4_sample` 或任何 `run_phase` 命令。
   - 只编辑报告/文档后，最后运行 `node p6/scripts/analyze_e9.mjs` 即可刷新 `p6/audit/artifact_manifest.csv` 的 sha256/字节/行数（并重建账本/审计 JSON；不调用 API）。manifest 在已有文件上重新扫描，不会包含 `p6/audit/artifact_manifest.csv` 自身。

## 4. 断点续跑、幂等性与预算守卫

- `run_phase.mjs` 每次启动都会扫描目标预算组的现有缓存，按 `model|prompt_sha|text_id|sample_idx` 去重：
  - 已满足 `n_valid >= k` 的文本跳过；缺哪个 `sample_idx` 就只补哪个；不覆盖已追加的调用行。
  - 有效样本不足 k 且总行数 < k + `--max-extra`（默认 2）时，用 `sample_idx = k, k+1` 追加额外尝试（`attempt_kind=extra`，base 为 `base`）；仍在 `parse_failed`/`low_n` 的行保留，不删除。
  - E5 即由此产生 2 条 extra 行（`sample_idx=3,4`）。`p6/audit/token_ledger.csv` 的 `retry_of` 为空，因为缓存 schema 没有该字段；请用 `attempt_kind`、`sample_idx` 判断重试关系。
- 并发与预算：worker 池并发由 `--concurrency` 控制（历史实际并发未写入 progress；日志/缓存未记录，按方案建议为 8–20）。每次调用前用粗略估算（分类 5,000 tokens、属性 6,000 tokens）检查 `--phase-cap`（预算组内）与 `--total-cap`（全缓存总计，默认 150M）；触及守卫即停止并写 `stop_reason` 到 progress。实际计费取 API usage；缺 usage 时才估算，本数据集 `usage_estimated=0`。
- 进度文件：`p6/progress/<cache-dir>.progress.json`；阶段结束写 `stage=finished`。注意 progress 只记录本次运行参数的一部分（sample/model/prompt/k/run 时间/tokens），未记录完整命令行、并发与 caps。
- 缓存语义：每个分片逐行 append，一行一次 API 调用；原始 `request`、`response_text`、`reasoning_text`、`raw_response`、`usage`、`parse` 等字段均保留。**不要手工编辑或删除缓存分片**。
- E1/E2 的旧归档目录（model probe、prompt_sha bug、failed reasoning、debug）不在最终 E2–E5 方法内，但被预算和 E9 审计刻意保留；`p6/audit/token_summary.json` 的 `by_logical_phase.E1` 包含它们。

## 5. 聚合脚本的副作用与重跑注意

- `analyze_e3.mjs` 会重写 `teacher_gate.json`（属性门字段重置为待评估）、`teacher_validation_report.md`（会丢掉 §12 E5 更新段）、`teacher_config.json` 与 `teacher_val_predictions.csv`。**如果重跑 `analyze_e3.mjs`，必须紧接着重跑 `analyze_e4.mjs`、`analyze_e5.mjs`、`analyze_e6.mjs`、`analyze_e7.mjs`，最后重跑 `analyze_e9.mjs`**，以恢复属性门状态、E3 报告 §12、Tier 同步和最终 manifest。单独重跑 `analyze_e3.mjs` 会留下不一致状态。
- `analyze_e4.mjs` 从 E4 缓存确定性重建 `teacher_soft_labels.csv` 和 E4 报告；不改调用缓存。
- `analyze_e5.mjs` 更新 `teacher_gate.json`、同步 `teacher_validation.csv`/`teacher_val_predictions.csv` 的 Tier/属性字段，并恢复/追加 E3 报告 §12；若 `analyze_e3` 后未重跑 E5，则属性门会停留在待评估状态。
- `analyze_e6.mjs` 会重建 `teacher_group_pairs.csv` 与 E6 表；`analyze_e7.mjs` 重建 E7 切片/案例与待办 JSON；两者均不生成 `teacher_b0_complementarity.csv`（blocked）。
- `p6/scripts/analyze_e9.mjs` 重建 `p6/audit/teacher_cache.jsonl`（如需）、`p6/audit/token_ledger.csv`、`p6/audit/token_summary.json`、`p6/audit/e9_audit.json`、`p6/audit/artifact_manifest.csv`；manifest 的路径相对仓库根（`p6/...`），字段 `file,stage,owner,bytes,lines,sha256`，排除 manifest 自身与 `*.tmp`。它会扫描 `p6/` 下所有文件计算哈希，故**应在最后运行**以覆盖最新文档。

## 6. 最终产物与消费者

| 产物 | 内容/行数 | 消费者与用途 |
|---|---|---|
| `p6/compliance_record.md` | G0 记录（用户转述官方答复）；原始附件待补 | 全员/审计 |
| `p6/config/teacher_config.json`、`config/prompts.json`、`config/attribute_gate.json` | 冻结模型/prompt/哈希/阈值 | P5/P7/P2/审计 |
| `p6/teacher_gate.json` | 唯一语言开关：Tier/soft_label_enabled/attribute_enabled/原因 | P5/P7 必须读取 |
| `p6/teacher_validation_report.md`、`p6/teacher_validation.csv`、`p6/analysis/teacher_validation_full.json` | E3 分语言验证；1200 篇 | P2/P7 复核 |
| `p6/teacher_val_predictions.csv` | E3 验证预测 1,200 行 + header | P7/P2 融合/复核（不得测试集重拟合） |
| `p6/teacher_soft_labels.csv` | E4 软标签 12,600 行 + header（3 语言 train） | P5 主训练 |
| `p6/teacher_attributes.csv`、`analysis/attribute_validation*` | E5 900 篇子集属性；全部门控失败 | P5 仅研究性消融，不作主监督 |
| `p6/teacher_group_pairs.csv`、`analysis/stability.md`、`e6_*` | E6 组内排序与稳定性/采样分析 | P5 探索性 rank；论文/P5 调参依据 |
| `analysis/ood_error_analysis.md`、`ood_slices.csv`、`error_cases.csv`、`e7_pending_b0.json` | E7 错误/OOD 切片；B0 互补性 blocked | P2/P7/论文；P5 误差诊断 |
| `p6/audit/teacher_cache.jsonl` | 合并缓存 147,207 行 / 617,692,785 bytes | 审计/离线重放 |
| `p6/audit/token_ledger.csv`、`p6/audit/token_summary.json`、`p6/audit/e9_audit.json`、`p6/audit/artifact_manifest.csv` | 逐调用账本、汇总、审计、文件清单 | P7/审计/复核 |
| `p6/README.md` | 目录/文件说明与状态速览 | 全员 |
| `p6/HANDOFF_P5.md`、`p6/HANDOFF_P7_P2.md`、本文件 | 交接说明与复现手册 | P5/P7/P2/全员 |
| `p6/analysis/teacher_b0_complementarity.csv` | **未生成（blocked）** | 待 P3/P4 提供 B0 val 预测与 `vocab.json` 后补跑 |

## 7. 已知例外与待办（审计口径）

`p6/audit/e9_audit.json` 的 `status` 为 `pass_with_documented_exceptions`，例外均在 audit 中记录：

1. E1 包含归档探索/失败行：模型探测 95 次（其中另测 7 个候选模型）、prompt_sha bug 重跑 1,392 次、reasoning/max_tokens 失败实验 12 次、debug 6 次；全部计费并保留。E2–E5 只使用冻结的 `deepseek-v4.1-flash` / TP1（E5 为 TP_ATTR）。
2. 共 62 行解析失败：E1 59（47 model_probe `empty_content` + 12 failed reasoning）+ E5 3；58 行 `response_text` 为空（全在 E1 失败实验），但 `raw_response`、`usage`、`request` 均保留；没有 HTTP 错误或 `usage_estimated` 行。
3. 别名返回部署名 `deepseek-v4.1-flash-1214-w4a8-ascend`；E1 prompt_sha bug 行使用非冻结哈希；E2 TP0/TP1、E3/E4 TP1 与 E5 TP_ATTR 全部匹配冻结哈希。
4. `retry_of` 为空（缓存 schema 无该字段）；E5 的 2 条 extra 行由 `attempt_kind=extra` 与 `sample_idx=3,4` 标识。
5. 逻辑阶段由缓存目录前缀推断；原始 `row.phase` 在归档目录中可能不同（如 E1_debug 记录为 E1_pilot、E2 为 E2_dev、E1_model_probe），两者均在账本中保留。
6. `compliance_record.md` 只有用户转述的官方答复，工作区没有原始 `.eml`/截图附件；未补造时间或附件。若审计需要，请用户补充原始凭证。
7. 根目录 `try_api.py` 含明文 API key；`p6/scripts/` 脚本不含 key。请轮换 key 并改用 `TEACHER_API_KEY`。
8. B0 互补性/UNK 比例切片 blocked：缺少 B0 在 1,200 条 E3 验证文本上的预测与 B0 `vocab.json`；`teacher_b0_complementarity.csv` 未生成，`error_cases.csv` 的语义 `manual_category` 留空（仅有客观 `heuristic_tags`）。

**不要调用测试集，不要在测试集上拟合/调参；holdout 由 P7/P2 按协议保留作单次最终评估。**
