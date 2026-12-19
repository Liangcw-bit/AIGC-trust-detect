# P6 → P7 / P2 交接说明（验证、审计、KD-X 边界与 B0 互补性契约）

> **状态**：E0–E7、E9 已完成；**E8（KD-X）默认关闭且未执行**；教师 API 调用已全部结束（147,207 次 / 73,890,041 tokens，已用 49.26%，剩余 76,109,959 tokens）。所有剩余分析（E6/E7/E9）均为离线、0 tokens。P6 **从未使用测试集**；工作区不存在测试集；holdout 3600 篇未被 P6 用于任何指标或调参（E7 读取 `texts.jsonl` 时直接丢弃 holdout 行）。

## 1. 给 P7 / P2 的核心结论

- 冻结教师：`deepseek-v4.1-flash`（API 返回部署名 `deepseek-v4.1-flash-1214-w4a8-ascend`）；最终 prompt `TP1`（E3/E4），`TP_ATTR`（E5）；temperature=0.7、top_p=0.95、E3/E4 `max_tokens=16`、E5 `max_tokens=120`、thinking=false；E3/E4 每篇 k=10，E5 每篇 k=3（最多 2 次额外重试）。配置冻结在 `p6/config/teacher_config.json`、`p6/config/prompts.json`、`p6/config/attribute_gate.json`；G1 阈值在 E3 前冻结（`p6/teacher_gate.json`），未做事后调整。
- G1 结论：Ancient Greek / Classical Chinese / Latin 通过软标签门（Tier B），Arabic 未通过（Tier C，`ai_recall 0.4533 < 0.50`）；E5 属性门全部失败（`attribute_enabled=false`）；Tier A 无。这是**预注册门控**的结论，不是事后调 prompt 的依据。
- E3 验证集（平衡 1,200 篇：每语言 300 = 150 HWT + 150 LGT）整体 macro-F1 **0.8573**、accuracy 0.8600、`recall_0=0.9967`、`recall_1=0.7233`、Brier 0.1158；错误 168 篇 = FP 2 + FN 166。启用 3 语言合计 macro-F1 **0.9036**；Arabic 0.7046。
- P6 的 G1 只说明教师可靠性，**不保证 KD/KD-X 有收益**；P5/P2/P7 仍须用 B0 基线与独立评测验证。P6 不替 P5/P7 承诺提交收益。
- P6 不训练 B0/学生，不写提交文件；只提供冻结教师侧预测、软标签、质量/误差分析与审计证据。

## 2. P7 / P2 应读取的验证产物

### 2.1 `p6/teacher_val_predictions.csv`（1,200 行 + header）

列：
`text_id, language, group_id, y_true, n_valid, n_attempts, n_ai, p_ai, p_ai_smooth, majority_label, agreement, prompt_version, prompt_id, prompt_sha, model, gate_tier`

- 仅 `split=val` 的 1,200 篇（各语言 300 = 150 HWT + 150 LGT；150 组/语言）；全部 `n_valid=10`、`teacher_status=ok`。
- **没有 `side` 列**：`side`、`split`、`n_chars`、`text/record_ids` 等请从 `p6/data/texts.jsonl` 按 `text_id` 连接；连接后应按 `text_id` 唯一性检查。`p_ai` 为原始经验概率，`p_ai_smooth` 为 α=0.5 平滑；`agreement` 为多数比例；`prompt_version` 前缀含 prompt_id+sha 短串；`gate_tier` 已于 E5 后同步。
- 与 `teacher_soft_labels.csv` 不同：验证预测是每篇 10 次的聚合；训练软标签在 `p6/teacher_soft_labels.csv`（见 §4）。
- P7 用途：与 B0/学生验证预测按 `text_id` 对齐，拟合 2–4 参数融合（**仅 KD-X 或分析**）；P7 负责冻结权重/阈值；**不得在测试集上重新拟合教师或融合**。Tier C 的 Arabic 不得在 P7 启用教师融合（按方案 8.3）。
- P2 用途：独立复核口径；不替代 P2 的独立最终评测。

### 2.2 验证报告与逐语言指标

| 语言 | 文本数 | macro-F1 | 95% CI（group cluster bootstrap, 1000 reps） | recall_0 | recall_1 | accuracy | Brier | ECE | Tier |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| Ancient Greek | 300 | 0.8717 | [0.8306, 0.9062] | 0.9867 | 0.7600 | 0.8733 | 0.1109 | 0.1100 | B |
| Arabic | 300 | 0.7046 | [0.6570, 0.7532] | 1.0000 | 0.4533 | 0.7267 | 0.2044 | 0.2730 | C |
| Classical Chinese | 300 | 0.8956 | [0.8607, 0.9263] | 1.0000 | 0.7933 | 0.8967 | 0.0866 | 0.1490 | B |
| Latin | 300 | 0.9432 | [0.9161, 0.9700] | 1.0000 | 0.8867 | 0.9433 | 0.0613 | 0.1177 | B |

- 文件：`p6/teacher_validation_report.md`、`p6/teacher_validation.csv`、`p6/analysis/teacher_validation_full.json`、`p6/analysis/teacher_reliability_curve.csv`、`p6/analysis/teacher_stability_by_m.csv`、`p6/analysis/teacher_error_cases.csv`。
- 注意：E3 是每语言 150 HWT + 150 LGT 的**平衡**验证，accuracy 不是 train 1:5 先验下的部署估计；跨语言比较应看 macro-F1/两类召回/Brier。描述性 1:5 重加权（不参与门控）见 `teacher_validation.csv`。
- E4 训练软标签（自然 1:5 先验，12,600 篇）的 accuracy 0.8527 / macro-F1 0.7970 仅为描述性检查，**不能与 E3 的 0.8573 直接比较**，也不能替代 P2 独立评测。

## 3. E8（KD-X）状态与重新开启条件

- **当前状态：默认关闭、未实现、未运行**。P6 没有任何测试时教师调用、`teacher_test_log.jsonl` 或测试集统计；工作区不存在测试集。E8 的关闭是既定默认状态，不是遗漏。
- 计划（`Task2_P6_实验方案.md` §4.9）只有在**同时满足**以下条件时才可重新评估是否进入 KD-X 预案：
  1. G0 书面明确允许“推理时逐篇调用 API 直接分类/融合”；
  2. E3 显示该语言教师可用，且 P7 在**验证集**上证明本地+教师融合优于本地；
  3. 测试集文本数 × 预注册采样次数 × 实测单次 token ≤ 剩余 token 上限（当前总剩余 76,109,959；测试集篇数未知，不能仅凭余额断言可覆盖，须按实际篇数重新估算）；
  4. 在测试集发布前冻结 prompt、模型、采样次数、融合权重与阈值；不根据测试集调参。
- 若未来开启，必须逐篇独立调用（不能多篇拼请求）；每次保存完整 prompt/response/usage 到 `teacher_test_log.jsonl`；默认 3 次独立采样（余额不足只能按测试集发布前预注册规则降为 1 次，不能看测试表现再决定）；P6 只返回每篇 `p_ai_teacher`，由 P7 按冻结公式合并，P6 不改阈值；不得用测试集任何统计做决策；预算不足则不启动，回退本地 B0/学生。
- 本题最终提交不依赖 E8 是否开启；P7/P5 应基于验证结果决定是否请求重新开启，且新开 E8 会产生新的调用与审计记录，需要追加日志与账本，不能沿用当前 147,207 次/73,890,041 tokens 的最终断言。

## 4. 软标签、属性与 E6/E7 产物（P7/P2 复核参考）

- `p6/teacher_soft_labels.csv`：12,600 行 + header；仅 3 个启用语言的 train；全部 `teacher_status=ok`、每篇 10 次有效调用。字段与使用规则见 `p6/HANDOFF_P5.md`。P7/P2 如做 KD-X 分析，可在验证集上评估教师软标签与学生的关系，但不得把 train 软标签当测试监督。
- `p6/teacher_attributes.csv`：900 篇 train 子集 × 6 属性（E5，3 语言）；属性门全部失败，`attribute_enabled=false`；不能当全训练集属性标注或主监督。
- E6（`p6/analysis/stability.md`、`e6_stability_by_m.csv`、`validation_uncertainty_buckets.csv`、`e4_uncertainty_buckets.csv`、`sampling_cost_benefit.csv`、`group_ordering_summary.csv`、`e6_full.json`、`p6/teacher_group_pairs.csv`）：
  - m=6/8/10 macro-F1 0.8604/0.8602/0.8573；Brier 0.1201/0.1167/0.1158；8→10 Δmacro-F1 **-0.0029**，新增约 12,494,300 tokens（全训练集口径）。k=10 是预先冻结并已付费完成的设置，E6 不支持“8→10 提升 macro-F1”的说法。
  - 全票一致桶 macro-F1 0.9269；high 0.7738；medium 0.5494；平票 42 篇全 LGT，macro-F1 不可定义（accuracy=1.0 不得当性能证据）。
  - 组内排序（E4 训练 10,500 对，2,100 组 × 5 LGT）：pair 正确率 0.9616、非平票 0.9880、平票 0.0267、全对组比例 0.8386；`gap=p_ai_lgt-p_ai_hwt`，训练集探索性排序信号，不是官方指标。P5/P7 若使用须按 `group_id` 防止泄漏/重复计数，且只作训练内信号、在验证集上选超参。
- E7（`p6/analysis/ood_error_analysis.md`、`ood_slices.csv`、`error_cases.csv`、`e7_full.json`、`e7_pending_b0.json`）：
  - 168 篇错误（FP 2 / FN 166）；高一致错误 96；全票一致却错 33；Greek 38、Arabic 82、Chinese 31、Latin 17。硬多数偏向人类类，建议 P5 用 `p_ai_smooth`；E7 未修改任何标签。
  - 长度/TTR/rep3 切片是 train 分布定义的内部 OOD 代理，样本小、类别/语言分布不均、未做显著性检验；rep3 分位阈值退化（Q1_low=773 篇）；`texts.jsonl` 无生成器/来源字段，无法做真正 leave-one-generator-out。**不能当官方 OOD 测试或用于测试调参**。
  - `error_cases.csv` 仅填客观 `heuristic_tags`；语义 `manual_category` 留空（未自动编造专名/现代词/风格模仿/高 UNK/疑似标签噪声）。高 UNK 与 B0 互补性因缺输入 blocked（见 §5）。

## 5. B0 互补性与 UNK 切片：blocked 契约

- 当前 P6 工作区只有 `data/`、`p6/`、方案文档与 `try_api.py`；**没有 B0 验证预测，也没有 B0 `vocab.json`/分词器产物**。因此 `p6/analysis/teacher_b0_complementarity.csv` **未生成**，也没有编造 UNK 分桶、Spearman 或条件准确率；`p6/audit/e9_audit.json` 与 `p6/analysis/e7_pending_b0.json` 均记录为 blocked。
- 解除阻塞所需输入（只允许相同的 1,200 条 E3 val `text_id`，不得使用 holdout/test）：
  1. B0 预测：`text_id, language, split, y_true, pred_b0, p_ai_b0/score`（与 `p6/teacher_val_predictions.csv` 的 `text_id` 一一对齐）；
  2. B0 词表（如 `vocab.json`）：用于 UNK 比例 = 未登录词数/总词数，按 train 分布分桶 `0`、`0-5%`、`5-10%`、`>10%`。
- 计划输出列：`text_id, language, group_id, y_true, teacher_pred, teacher_p_ai, b0_pred, b0_p_ai, teacher_correct, b0_correct, overlap_category`，其中 `overlap_category ∈ {both_correct, teacher_wrong_b0_right, teacher_right_b0_wrong, both_wrong}`；计划的四格错误重叠、Spearman(teacher p_ai, B0 score)、P(teacher correct | B0 wrong)、P(B0 correct | teacher wrong) 与 UNK 条件准确率均为占位统计，不拟合融合权重。详细契约见 `p6/analysis/e7_pending_b0.json`。
- 在 P3/P4 提供上述产物前，P7/P2 **不应假设 P6 已有 B0 互补性结论**；补齐后可离线补跑（不需教师 API 调用），再更新 manifest/E9 记录。

## 6. 审计、预算、合规与已知例外

- 预算最终值（`p6/audit/token_summary.json`）：E1 2,505 / 1,207,844；E2 4,000 / 1,949,690；E3 12,000 / 5,823,860；E4 126,000 / 63,250,790；E5 2,702 / 1,657,857；合计 **147,207 次 / 73,890,041 tokens**（硬上限 150M 的 49.26%）；剩余 76,109,959（其中阶段预算 68,609,959 + 预留 7,500,000）。所有阶段均在上限内；E6/E7/E9 为 0 tokens。
- 审计文件：
  - `p6/audit/teacher_cache.jsonl`：合并缓存 147,207 行 / 617,692,785 bytes，由 10 个目录、32 个分片按字节原样拼接；每行有完整 request/response/usage，不删行、不改字段。
  - `p6/audit/token_ledger.csv`：147,207 行 + header；逐调用字段含逻辑/记录阶段、cache 路径、purpose、text/group/language/split/side、prompt/model、usage、accounted、status、parse、HTTP、latency 等。
  - `p6/audit/token_summary.json`：总预算与按阶段/目录/用途汇总。
  - `p6/audit/e9_audit.json`：`status=pass_with_documented_exceptions`；含合并缓存校验、schema/request-response 完整性、模型版本、prompt 身份、parse 结果、split/泄漏审计、最终配置、API key 扫描、已知例外与待办。
  - `p6/audit/artifact_manifest.csv`：全部 P6 文件（不含 manifest 自身；行数以 manifest 为准）的 `file,stage,owner,bytes,lines,sha256`；路径相对仓库根（`p6/...`）。**P7/P2 使用产物前可核对这些 sha256**；新增/修改任何 P6 文件后应最后重跑 `node p6/scripts/analyze_e9.mjs` 刷新 manifest。
- 合规：G0=`allowed_offline_distill`，依据用户转述的 Task 2 主办方书面答复（原文见 `p6/compliance_record.md`）；允许离线蒸馏/软标签/属性软标签/公开预训练嵌入/API LLM 检测，要求严格保留所有 prompt/response/CoT 与日志、不得引入外部数据；**原始 `.eml`/截图附件不在工作区**，仅有转述原文，未补造时间或附件，若审核需要请用户补充。P6 仅用官方 `2_train.json`，无外部语料/RAG/联网检索；不生成新文本。
- 已知例外（均已写入 `p6/audit/e9_audit.json`）：
  1. E1 包含归档探索：`E1_model_probe`（95 次，含 7 个其他候选模型）、prompt_sha bug 重跑 1,392 次、failed reasoning/max_tokens 12 次、debug 6 次；全部计费保留，E1 合计 2,505 次 / 1,207,844 tokens；
  2. 62 行解析失败（E1 59 = 47 model_probe empty_content + 12 failed reasoning；E5 3）；58 行 `response_text` 为空（全在 E1 失败实验），但 `raw_response`/`usage`/`request` 保留；HTTP 错误 0、`usage_estimated` 0；
  3. API 返回部署名 `deepseek-v4.1-flash-1214-w4a8-ascend`（别名 `deepseek-v4.1-flash` 的预期解析）；E1 bug 行哈希非冻结，E2 TP0/TP1、E3/E4 TP1、E5 TP_ATTR 全部匹配冻结哈希；
  4. `retry_of` 在 `p6/audit/token_ledger.csv` 为空（缓存 schema 无该字段），请用 `attempt_kind`（base/extra）与 `sample_idx`；E5 的 2 条 extra 为 `sample_idx=3,4`；
  5. 逻辑阶段按缓存目录前缀分配，原始 `row.phase` 在归档目录中可能不同（E1_debug=E1_pilot、E2 目录=E2_dev、E1_model_probe），账本同时保留两者；
  6. 根目录 `try_api.py` 含明文 API key；`p6/scripts/` 代码不含 key；建议轮换并改用 `TEACHER_API_KEY`；
  7. B0 互补性/UNK 切片 blocked；`error_cases.csv` 语义 `manual_category` 留空；
  8. 合规原件缺失（仅转述文本）；E8 关闭（无测试时日志）。
- 不要使用测试集，不要基于测试集拟合/选阈值；holdout 由 P7/P2 按协议保留作**单次**最终评估，P6 未使用 holdout。

## 7. 产物索引（P7 / P2）

| 产物 | 用途 |
|---|---|
| `p6/teacher_gate.json` | 唯一语言开关与逐语言原因；Tier A/B/C |
| `p6/config/teacher_config.json`、`prompts.json`、`attribute_gate.json` | 冻结模型/prompt/哈希/参数/阈值 |
| `p6/teacher_val_predictions.csv` | 1,200 条验证预测；融合/复核 |
| `p6/teacher_validation_report.md`、`p6/teacher_validation.csv`、`p6/analysis/teacher_validation_full.json` | E3 报告/指标/CI/校准 |
| `p6/teacher_soft_labels.csv` | 12,600 条训练软标签（P5 主用；P7 参考） |
| `p6/teacher_attributes.csv` | 900 条属性子集；未过门控，仅研究性 |
| `p6/teacher_group_pairs.csv` | 10,500 条训练组对；E6 探索性 rank |
| `p6/analysis/stability.md`、`e6_*`、`validation_uncertainty_buckets.csv`、`e4_uncertainty_buckets.csv`、`sampling_cost_benefit.csv`、`group_ordering_summary.csv` | E6 稳定性/置信度/成本/组排序 |
| `p6/analysis/ood_error_analysis.md`、`ood_slices.csv`、`error_cases.csv`、`e7_full.json`、`e7_pending_b0.json` | E7 OOD/误差诊断/B0 契约 |
| `p6/audit/teacher_cache.jsonl`、`p6/audit/token_ledger.csv`、`p6/audit/token_summary.json`、`p6/audit/e9_audit.json`、`p6/audit/artifact_manifest.csv` | 审计、账本、预算、文件清单 |
| `p6/compliance_record.md` | G0 合规记录（原始附件待补） |
| `p6/README.md`、`p6/run_p6.md`、`p6/HANDOFF_P5.md`、本文件 | 目录说明、复现手册与交接 |
| `p6/analysis/teacher_b0_complementarity.csv` | **未生成（blocked）** |

## 8. 复核/使用前的检查清单

1. 先读 `teacher_gate.json` 确认语言/Tier/属性开关；不要把 Arabic 当启用语言，也不要启用属性监督。
2. 以 `text_id` 为唯一键连接 `texts.jsonl`、`teacher_val_predictions.csv` 和 B0/学生预测；检查 1,200 个 val ID 无重复、无缺失；不要依赖 `teacher_val_predictions.csv` 中不存在的 `side` 列。
3. 概率融合/阈值/权重只在验证集拟合并在测试集发布前冻结；不要用测试集统计、不要反复用 holdout 调参；P2 用独立最终评测确认。
4. 若只看 E4 指标，请记住自然 1:5 先验、3 个启用语言，不能与 E3 平衡验证直接对比。
5. 不要调用教师 API；缓存重放/离线聚合见 `p6/run_p6.md`（`p6/scripts/analyze_e3.mjs` 后有副作用，必须按顺序重跑 E4/E5/E6/E7/E9）。
6. 若 P7 想开启 KD-X，按 §3 四项条件重新评估并取得明确同意，先冻结配置再接触测试集；当前按默认关闭交付。
7. 若需要 B0 互补性或 UNK 切片，请 P3/P4 提供 §5 输入后再补跑；不要假设当前不存在的结果。
8. P2 报告中建议如实记录负面/边界结果：Arabic Tier C、E5 属性全失败、k=8→10 无 macro-F1 增益（-0.0029）、B0 互补性 blocked、E1/E5 失败调用已计费、E8 关闭。
