# P6 教师信号与审计

> 仓库根目录即 P6 交付目录（不再有 `p6/` 子目录）；官方原始数据、方案文档和 `try_api.py` 仅本地保留、不在仓库内。
>
> **状态**：E0–E7、E9 已完成；E8（KD-X）默认关闭、未执行。教师 API 调用已全部结束（147,207 次 / 73,890,041 tokens，占 150M 硬上限的 49.26%），后续步骤均为离线、0 tokens。**不要调用教师 API；不要使用测试集或 holdout 调参**（工作区没有测试集，holdout 由 P7/P2 保留作单次最终评估）。

- 教师：`deepseek-v4.1-flash`；最终 prompt `TP1`（E3/E4）、`TP_ATTR`（E5）；k=10（E3/E4）、k=3（E5）；G1 阈值在 E3 前冻结，未事后调整。
- G1 结论：Ancient Greek、Classical Chinese、Latin 为 Tier B，启用软标签；Arabic 为 Tier C（`ai_recall 0.4533 < 0.50`），不启用软标签，P5 使用 B0 fallback。E5 属性门全部失败（`attribute_enabled=false`）。
- E3 平衡验证（1,200 篇）：macro-F1 **0.8573**、accuracy 0.8600、`recall_0=0.9967`、`recall_1=0.7233`。E4 训练软标签（12,600 篇，自然 1:5 先验）：accuracy 0.8527、macro-F1 0.7970（不可与 E3 直接比较）。
- 审计状态：`pass_with_documented_exceptions`；B0 互补性/UNK 切片因缺少 B0 预测与 `vocab.json` 处于 blocked。E8 默认关闭。

## 顶层文件（先看这些）

| 文件 | 用途 |
|---|---|
| `README.md` | 本说明：目录、文件与状态速览 |
| `HANDOFF_P5.md` | P5 交接：语言门控、软标签字段、使用规则与风险 |
| `HANDOFF_P7_P2.md` | P7/P2 交接：验证预测、E8 边界、B0 契约、审计与例外 |
| `run_p6.md` | 运行/复现手册：命令顺序、预算、副作用与核查口径 |
| `compliance_record.md` | G0 合规记录（仅用户转述的官方答复；原始 .eml/截图不在工作区） |
| `teacher_gate.json` | **唯一语言开关**：Tier、`soft_label_enabled`、`attribute_enabled`、原因 |
| `teacher_soft_labels.csv` | 12,600 行训练软标签（3 个启用语言，仅 train）；P5 主用，优先 `p_ai_smooth` |
| `teacher_val_predictions.csv` | 1,200 行 E3 验证预测（含 `p_ai`、`p_ai_smooth`、`majority_label` 等） |
| `teacher_validation.csv` / `teacher_validation_report.md` | E3 分语言指标、校准与验证报告 |
| `teacher_e4_quality_report.md` | E4 软标签质量报告（字段/平滑公式/分语言质量） |
| `teacher_attributes.csv` | 900 行 E5 属性子集；全部门控失败，仅研究性使用 |
| `teacher_group_pairs.csv` | 10,500 行训练组对（E6 探索性组内排序信号） |

## 目录

| 目录 | 内容 |
|---|---|
| `scripts/` | 全部 `.mjs` 脚本（准备/运行/分析/下载/探测/公共库）；**从仓库根目录运行**，如 `node scripts/analyze_e9.mjs` |
| `config/` | 冻结配置：`teacher_config.json`、`prompts.json`、`attribute_gate.json` |
| `data/` | 冻结数据：`texts.jsonl`（24,000 篇：train 16,800 / val 3,600 / holdout 3,600）、`groups.jsonl`、`split.json`、`samples/` |
| `cache/` | 原始 API 调用缓存（10 个目录、32 个分片，逐行含完整 request/response/usage）；**不要删改**，默认不入库 |
| `analysis/` | E1–E9 分析明细与报告：E4 质量明细、E3 完整 JSON/错误案例、E5 属性验证、E6 `stability.md`、E7 `ood_error_analysis.md`、E1 `pilot_report.json` 等 |
| `audit/` | `teacher_cache.jsonl`（合并缓存 147,207 行 / 617,692,785 bytes）、`token_ledger.csv`、`token_summary.json`、`e9_audit.json`、`artifact_manifest.csv` |
| `progress/` | 各阶段断点续跑进度快照 |
| `logs/` | E4/E5 运行日志（E1–E3 未保留完整 stdout） |

## 下游最小用法

- **P5**：读 `teacher_gate.json` → 只对 `soft_label_enabled=true` 的 3 个语言用 `teacher_soft_labels.csv`，主目标用 `p_ai_smooth`；Arabic 用 B0 fallback；不要用属性监督；按 `text_id`/`group_id` 避免重复计数和泄漏。
- **P7/P2**：读 `teacher_val_predictions.csv` 与 `teacher_validation_report.md`；验证融合/阈值只在 val 上做并在测试发布前冻结；Arabic 不启用教师融合；E8 未开启，不要假设有测试时教师日志。
- **B0 互补性**：blocked；输入契约见 `analysis/e7_pending_b0.json`，不要假设已有结果。

## 复现与核查

- 只改文档/报告后，最后运行 `node scripts/analyze_e9.mjs` 刷新 `audit/artifact_manifest.csv`、账本与审计 JSON（离线，不调用 API）。
- **不要重跑** `prepare_dataset`、`make_samples`、`prepare_e4_sample` 或任何 `run_phase`；完整命令顺序与注意事项见 `run_p6.md`。`analyze_e3.mjs` 有副作用，重跑后必须按顺序重跑 E4/E5/E6/E7/E9。
- `audit/artifact_manifest.csv` 给出除自身外所有 P6 交付文件的 `file,stage,owner,bytes,lines,sha256`；可用它核验产物完整性。

## Git 协作与大文件

- `.gitignore` 默认排除超大原始文件：`cache/`、`audit/teacher_cache.jsonl`、`audit/token_ledger.csv`（合计约 1.3 GB；部分 E4 分片约 180 MB）。如需一起共享，请改用 Git LFS 或网盘，并保留 `artifact_manifest.csv` 校验。
- 仅本地保留、不入库：`raw_data/`（官方原始 `2_train.json`）、`Task2_*.md` 方案文档、`try_api.py`；如果要从零重跑 `prepare_dataset.mjs`，需把官方原始文件放到 `raw_data/2_train.json`。
- 本地 `try_api.py` 含明文 API key；仓库内不含 key。建议轮换 key，并改用环境变量 `TEACHER_API_KEY`。
