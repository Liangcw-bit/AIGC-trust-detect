# P6-E3 教师分语言验证报告（G1）

## 1. 结论摘要

- 冻结教师：`deepseek-v4.1-flash`，prompt：`TP1`（含官方 `language` 字段），每篇 10 次，temperature=0.7，top_p=0.95，`chat_template_kwargs.enable_thinking=false`。
- 验证样本：1,200 条验证集文本（每语言 300 条 = 150 HWT + 150 LGT；每语言 150 个 `group_id`），共 12,000 次调用。未使用训练部分、留出集或测试集；E3 前已冻结 G1 阈值。
- **通过软标签门（当前 Tier B）：** Ancient Greek、Classical Chinese、Latin。
- **未通过软标签门（Tier C）：** Arabic。
- E5 属性验证：`attribute_enabled=true`：无；`attribute_enabled=false`：Ancient Greek、Classical Chinese、Latin（Arabic 未进入 E5，仍为 Tier C）。当前 Tier A：无；Tier B：Ancient Greek、Classical Chinese、Latin；Tier C：Arabic。详见 `p6/analysis/attribute_validation.md`。
- E4 仅覆盖 Ancient Greek、Classical Chinese、Latin 的 `split=train` 唯一文本，共 12,600 条；按当前实测均值估算 10 次采样约 62,471,220 tokens（实际以响应 usage 为准）。

## 2. 样本与冻结口径

- `teacher_config.json` 已在 E2 结束冻结，E3 未改模型、prompt、temperature、top_p 或 max_tokens。
- G1 阈值在 E3 开始前写入方案；本报告不做事后阈值调整。
- `TP1` 的 user 模板包含官方 `language` 字段，因此 `prompt_sha` 按语言不同；`teacher_config.json` 与 `teacher_gate.json` 都保存了 `prompt_sha_by_language`。
- 所有原始 request、response、usage 和 raw response 保存在 `p6/cache/E3_teacher_val/<language>.jsonl`。

| 语言 | prompt_sha |
| --- | --- |
| Ancient Greek | `cfac39a14224c6ffcfa7a49c32bfb18200c9469aff8dcb403c530a362eb42aef` |
| Arabic | `3fba2799734ba2093396511893a0c6dffd0f95524ff14c1772da1edd409eeb5f` |
| Classical Chinese | `de20e0525a63ae7f58ef0048208def3e33dfc5531eaa2458aab47a6523191454` |
| Latin | `adc8dee7f97c98ab2ed9789bce7084fdcdec32a5b72855e82bfae6fa6a503173` |

## 3. G1 阈值（预先冻结）

| 条件 | 阈值 |
|---|---:|
| 解析成功样本比例 | ≥ 0.95 |
| 多数投票 macro-F1 | ≥ 0.65 |
| macro-F1 95% CI 下界 | > 0.55 |
| 人类类召回率 | ≥ 0.50 |
| AI 类召回率 | ≥ 0.50 |
| 平均多数比例 | ≥ 0.60 |
| 5:5 平票率 | 报告，不单独否决 |

属性门的额外前提：教师 macro-F1 ≥ 0.75；随后 E5 还需检查 ICC、Spearman 和属性解析率。

## 4. 分语言分类结果

| 语言 | 文本 | 调用 | 解析成功率 | macro-F1 | 95% CI（cluster bootstrap） | 人类召回 | AI 召回 | accuracy | balanced acc. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ancient Greek | 300 | 3000 | 100.00% | 0.8717 | [0.8306, 0.9062] | 0.9867 | 0.7600 | 0.8733 | 0.8733 |
| Arabic | 300 | 3000 | 100.00% | 0.7046 | [0.6570, 0.7532] | 1.0000 | 0.4533 | 0.7267 | 0.7267 |
| Classical Chinese | 300 | 3000 | 100.00% | 0.8956 | [0.8607, 0.9263] | 1.0000 | 0.7933 | 0.8967 | 0.8967 |
| Latin | 300 | 3000 | 100.00% | 0.9432 | [0.9161, 0.9700] | 1.0000 | 0.8867 | 0.9433 | 0.9433 |

CI 按 `group_id` 做 1,000 次 cluster bootstrap（seed=42）；每语言 150 个 `group_id`。

整体（1,200 条，macro-F1 0.8573，CI [0.8387, 0.8757]）：accuracy=0.8600，balanced accuracy=0.8600，人类召回=0.9967，AI 召回=0.7233。

## 5. 软标签质量与一致性

| 语言 | AUC | Brier | ECE | 平均熵 | 平均多数比例 | 全票一致 | 平票率 | 平均 token/次 | 平均延迟 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ancient Greek | 0.9324 | 0.1109 | 0.1100 | 0.3852 | 0.8740 | 47.33% | 1.67% | 504.50 | 4677.40 |
| Arabic | 0.9286 | 0.2044 | 0.2730 | 0.3443 | 0.8810 | 54.33% | 5.33% | 453.87 | 4298.00 |
| Classical Chinese | 0.9854 | 0.0866 | 0.1490 | 0.2907 | 0.9017 | 62.00% | 2.67% | 531.72 | 4705.20 |
| Latin | 0.9877 | 0.0613 | 0.1177 | 0.3138 | 0.8970 | 56.33% | 4.33% | 451.19 | 4904.30 |

- ECE 使用 10 桶，基于 `p_ai_raw`；可靠性曲线见 `p6/analysis/teacher_reliability_curve.csv`。
- 平均归一化熵即二分类 `p_ai_raw` 的 base-2 熵（取值 [0,1]）。
- 描述性 1:5 类先验重加权（不参与门控）：整体 weighted accuracy=0.7689，weighted F1=0.8443；各语言值见 `teacher_validation.csv`。

## 6. 混淆矩阵

| 语言 | TP（AI→AI） | FP（人类→AI） | TN（人类→人类） | FN（AI→人类） |
| --- | --- | --- | --- | --- |
| Ancient Greek | 114 | 2 | 148 | 36 |
| Arabic | 68 | 0 | 150 | 82 |
| Classical Chinese | 119 | 0 | 150 | 31 |
| Latin | 133 | 0 | 150 | 17 |

## 7. G1 逐语言判定

| 语言 | soft_label_enabled | attribute_enabled | attribute_status | Tier | 未通过项 |
| --- | --- | --- | --- | --- | --- |
| Ancient Greek | true | false | failed | B | attr: usable_attributes 2 < 3 |
| Arabic | false | false | not_eligible | C | ai_recall 0.4533 < 0.5000 |
| Classical Chinese | true | false | failed | B | attr: usable_attributes 0 < 3 |
| Latin | true | false | failed | B | attr: usable_attributes 2 < 3 |

判定依据写入 `p6/teacher_gate.json`，字段包括 `soft_label_enabled`、`attribute_enabled`、`attribute_status`、`tier`、检查项与原因。未通过的原因逐项记录，不做人工覆盖。

## 8. 1–10 次子采样稳定性

| 语言 | m=1 | m=2 | m=3 | m=5 | m=7 | m=10 |
| --- | --- | --- | --- | --- | --- | --- |
| Ancient Greek | 0.8177 | 0.8399 | 0.8353 | 0.8379 | 0.8612 | 0.8717 |
| Arabic | 0.7140 | 0.8011 | 0.7170 | 0.6804 | 0.7004 | 0.7046 |
| Classical Chinese | 0.8469 | 0.9028 | 0.8607 | 0.8678 | 0.8852 | 0.8956 |
| Latin | 0.8956 | 0.9499 | 0.9025 | 0.9058 | 0.9161 | 0.9432 |
| ALL | 0.8207 | 0.8743 | 0.8315 | 0.8266 | 0.8440 | 0.8573 |

`stability_by_m.csv` 给出每个 m 的完整数值（含 accuracy、平均多数比例、全票一致与平票率）。只使用前 m 个 sample_idx；不改变主分析使用全部 10 次采样的口径。

## 9. 失败分析

- 调用可靠性：E3 共 12000 次调用，解析成功 12000 次；解析失败 0 次，HTTP 异常 0 次，截断（finish_reason=length）0 次。
- 每语言每次平均 token：Ancient Greek 504.50；Arabic 453.87；Classical Chinese 531.72；Latin 451.19。

| 语言 | 错误总数 | FP | FN | 高置信错误（≥0.8） | 正确项平均多数比例 | 错误项平均多数比例 |
| --- | --- | --- | --- | --- | --- | --- |
| Ancient Greek | 38 | 2 | 36 | 21 | 0.8866 | 0.7868 |
| Arabic | 82 | 0 | 82 | 51 | 0.9110 | 0.8012 |
| Classical Chinese | 31 | 0 | 31 | 17 | 0.9171 | 0.7677 |
| Latin | 17 | 0 | 17 | 7 | 0.9053 | 0.7588 |

高置信错误样例（每语言最多 2 个；完整列表见 `p6/analysis/teacher_error_cases.csv`）：

| 语言 | text_id（前 12 位） | side | y_true | 判为 | p_ai | 多数比例 | 类型 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ancient Greek | 13f2984acf14 | LGT | 1 | 0 | 0.0000 | 1.0000 | FN_AI_as_human |
| Ancient Greek | 1b33d16a1c2a | LGT | 1 | 0 | 0.0000 | 1.0000 | FN_AI_as_human |
| Arabic | 024a4a33c701 | LGT | 1 | 0 | 0.0000 | 1.0000 | FN_AI_as_human |
| Arabic | 096d17c59706 | LGT | 1 | 0 | 0.0000 | 1.0000 | FN_AI_as_human |
| Classical Chinese | 71e8ffdd53cc | LGT | 1 | 0 | 0.0000 | 1.0000 | FN_AI_as_human |
| Classical Chinese | a8f1aac66d95 | LGT | 1 | 0 | 0.0000 | 1.0000 | FN_AI_as_human |
| Latin | 1548ec47ab6c | LGT | 1 | 0 | 0.0000 | 1.0000 | FN_AI_as_human |
| Latin | 75a9dadbe552 | LGT | 1 | 0 | 0.0000 | 1.0000 | FN_AI_as_human |

- 未通过语言：Arabic。Arabic 的 AI 召回 0.4533 < 0.50；其人类召回为 1.0000，因此 82 个错误全部是把 AI 文本判为人类（FN）。
- 该结果与 E2 的 TP1 开发集表现一致：Arabic 是 TP1 的最弱语言（dev macro-F1 0.6435）。E3 的 macro-F1 虽高于 G1 的 0.65 门槛，但 AI 召回未过 0.50 门槛；这是预注册门槛下的判定，不是事后改 prompt 的依据。

- 通过语言中，Ancient Greek、Classical Chinese、Latin 的两类召回和宏平均均明显高于门槛；Greek 与 Chinese 的 AI 召回相对较低（0.7600 / 0.7933），但均 ≥0.50。
本阶段不作错误驱动的 prompt 调整；失败语言保留验证结果用于负面结果与 OOD 分析，但其软标签不进入 E4，也不交给 P5 作为 KD 监督。

## 10. Token 与审计

- E3 本次调用 token：**5,823,860**；平均每次 485.32 tokens。
- 全部缓存（含 E1/E2 探索、已归档的 bug 试跑与模型探测）：**8,981,394** tokens / 18,505 次调用。以上为 E3 完成时快照；最终全阶段累计见 p6/audit/token_summary.json（147,207 次调用 / 73,890,041 tokens）。
- 累计仍低于 1.5 亿硬上限；E3 阶段消耗 5,823,860 tokens，低于阶段 10M 上限。
- 原始 prompt、response、usage、raw_response 均保留；未调用外部检索、联网或外部语料。

## 11. 给 P5 / P7 / P2 的交接说明

- **P5**：读取 `teacher_gate.json` 与 `teacher_soft_labels.csv`；只训练 `soft_label_enabled=true` 的语言。Arabic 使用 B0 fallback，不进入 KD 主训练。`attribute_enabled` 当前全部为 false；若 E5 通过某个语言的属性门，再更新 gate。
- **P7**：`teacher_val_predictions.csv` 提供验证集每篇文本的 n_valid、p_ai、majority_label、agreement、prompt_id、model 和 gate_tier，可用于 KD-X 融合/复核；不得在测试集上重新拟合教师。
- **P2**：本报告和 `teacher_validation.csv` 是独立复核口径；P6 的分语言验证不能替代 P2 的独立最终评测。

- 生成文件：`p6/teacher_validation_report.md`、`p6/teacher_validation.csv`、`p6/teacher_gate.json`、`p6/teacher_val_predictions.csv`、`p6/analysis/teacher_validation_full.json`。

## 12. E5 属性验证更新

- E5 仅对 Ancient Greek、Classical Chinese、Latin 执行 3 次/篇的 `TP_ATTR` 属性采样；Arabic 未进入 E5。
- `attribute_enabled=true`：无；`attribute_enabled=false`：Ancient Greek、Classical Chinese、Latin。
- 更新后的 Tier：Tier A = 无；Tier B = Ancient Greek、Classical Chinese、Latin；Tier C = Arabic。
- 属性门阈值与预期方向在 E5 前冻结；逐属性 ICC、Spearman、边界比例和 0/100 检查见 `p6/analysis/attribute_validation.md` 与 `p6/analysis/attribute_validation.csv`。
- `teacher_gate.json` 已更新；`teacher_val_predictions.csv` 与 `teacher_validation.csv` 的 gate tier/attribute 字段已同步。

（本报告未使用测试集；未进行任何测试集统计或调参。）

