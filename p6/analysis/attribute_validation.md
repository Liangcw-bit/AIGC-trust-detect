# P6-E5 属性可行性验证报告

## 1. 结论摘要

- 评估语言：Ancient Greek、Classical Chinese、Latin；样本 900 篇训练文本（每语言 300 篇 = 150 HWT + 150 LGT），每篇 3 次 `TP_ATTR` 调用，共 2,702 次调用。
- `attribute_enabled=true`：无；`attribute_enabled=false`：Ancient Greek、Classical Chinese、Latin。
- Tier A：无；Tier B：Ancient Greek、Classical Chinese、Latin。Arabic 未进入 E5，仍为 Tier C。
- 属性门阈值与预期方向在 E5 前冻结于 `p6/config/attribute_gate.json`；未做 E5 后阈值调整。

## 2. 样本、prompt 与门控口径

- 样本：`p6/data/samples/sample_e5_gated.json`，仅包含 G1 软标签通过且教师 macro-F1 ≥0.75 的语言；Arabic（Tier C）不在其中。
- 模型：`deepseek-v4.1-flash`；prompt：`TP_ATTR`；temperature=0.7，top_p=0.95；响应需包含六个 0–100 整数属性。
- 重复次数：每篇 3 次；阶段 token 上限 4M。

门控规则（冻结）：

| 条件 | 阈值 |
|---|---:|
| 教师 macro-F1 前提 | ≥ 0.75 |
| 属性解析成功率 | ≥ 0.95 |
| 单属性 ICC(2,1) | ≥ 0.6 |
| |Spearman(均值, y_true)| | ≥ 0.3 |
| 可用属性数 | ≥ 3 |
| 严重边界集中 | max(0 比例, 100 比例) < 0.9 |

属性方向定义（E5 前冻结）：

| 属性 | 预期方向（AI 更高为正） | 解释 |
| --- | --- | --- |
| classical_naturalness | negative | AI 文本应较不地道 → AI 得分更低 |
| modern_trace | positive | 现代词汇/句法/格式痕迹 → AI 得分更高 |
| syntactic_regularity | positive | AI 句法更规整 → AI 得分更高 |
| repetition | positive | AI 更重复 → AI 得分更高 |
| rhetorical_naturalness | negative | AI 修辞自然度更低 → AI 得分更低 |
| stylistic_consistency | positive | AI 全文风格更一致 → AI 得分更高 |

## 3. 调用可靠性与成本

| 语言 | 文本 | 调用 | 解析成功率 | n_valid 最小/均值 | low_n | 平均 token/次 | p50/p95 token |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ancient Greek | 300 | 900 | 100.00% | 3/3.00 | 0 | 620.68 | 613.00/759.00 |
| Classical Chinese | 300 | 902 | 99.67% | 2/3.00 | 1 | 655.03 | 672.00/718.00 |
| Latin | 300 | 900 | 100.00% | 3/3.00 | 0 | 564.89 | 556.00/667.00 |

- 解析失败：E5 有 3 次调用解析失败（总调用 2702，总解析成功率 99.89%）。失败集中在 1 篇文本：模型输出了拼写错误的键名（如 `syntactic_regularness`），导致缺少完整六属性对象；这些文本由额外重试补到 2 个有效评分，主分析将其标记为 `low_n`，ICC 使用完整三次评分的文本。阈值仍为解析成功率 ≥95%。

- E5 token 消耗：**1,657,857** tokens；E5 后全部缓存累计（含探索、归档与 E4）73,890,041 tokens。

## 4. 语言级属性门

| 语言 | teacher macro-F1 | 解析成功率 | 可用属性数 | attribute_enabled | Tier | 原因 |
| --- | --- | --- | --- | --- | --- | --- |
| Ancient Greek | 0.8717 | 100.00% | 2 | false | B | usable_attributes 2 < 3 |
| Classical Chinese | 0.8956 | 99.67% | 0 | false | B | usable_attributes 0 < 3 |
| Latin | 0.9432 | 100.00% | 2 | false | B | usable_attributes 2 < 3 |

## 5. 逐属性 ICC、Spearman 与边界效应

| 语言 | 属性 | ICC(2,1) | Spearman ρ | 预期方向 | 方向正确 | |ρ|≥0.30 | 边界最大比例 | 可用 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ancient Greek | classical_naturalness | 0.8006 | 0.5331 | negative | false | true | 0.0000 | false |
| Ancient Greek | modern_trace | 0.7408 | 0.0547 | positive | true | false | 0.0000 | false |
| Ancient Greek | syntactic_regularity | 0.8836 | 0.8101 | positive | true | true | 0.0000 | true |
| Ancient Greek | repetition | 0.8056 | -0.2299 | positive | false | false | 0.0000 | false |
| Ancient Greek | rhetorical_naturalness | 0.8704 | 0.7409 | negative | false | true | 0.0000 | false |
| Ancient Greek | stylistic_consistency | 0.8500 | 0.7203 | positive | true | true | 0.0000 | true |
| Classical Chinese | classical_naturalness | 0.9336 | -0.0619 | negative | true | false | 0.0000 | false |
| Classical Chinese | modern_trace | 0.9287 | 0.0795 | positive | true | false | 0.0000 | false |
| Classical Chinese | syntactic_regularity | 0.7957 | 0.2674 | positive | true | false | 0.0000 | false |
| Classical Chinese | repetition | 0.7687 | -0.0771 | positive | false | false | 0.0000 | false |
| Classical Chinese | rhetorical_naturalness | 0.7630 | -0.0450 | negative | true | false | 0.0000 | false |
| Classical Chinese | stylistic_consistency | 0.7703 | -0.0563 | positive | false | false | 0.0000 | false |
| Latin | classical_naturalness | 0.8431 | 0.7702 | negative | false | true | 0.0000 | false |
| Latin | modern_trace | 0.6156 | 0.1492 | positive | true | false | 0.0000 | false |
| Latin | syntactic_regularity | 0.9038 | 0.8652 | positive | true | true | 0.0000 | true |
| Latin | repetition | 0.8209 | -0.2557 | positive | false | false | 0.0000 | false |
| Latin | rhetorical_naturalness | 0.8739 | 0.8342 | negative | false | true | 0.0000 | false |
| Latin | stylistic_consistency | 0.8792 | 0.8363 | positive | true | true | 0.0000 | true |

说明：

- ICC(2,1) 使用完整 3 次评分的文本；Chinese 有 1 篇 base 3 次全部解析失败、2 次重试成功，`n_valid=2`，不进入 complete-case ICC。
- `边界最大比例` 取该语言该属性所有有效原始评分中 0 与 100 占比的较大值；`<0.90` 才通过，用于排除严重地板/天花板。
- `|ρ|≥0.30` 与方向正确共同判定 Spearman；属性标签方向以 AI=1 为正，按冻结的预期方向判断。
- 各属性均值、标准差、0/100 比例和完整原因见 `p6/analysis/attribute_validation.csv`。

## 6. 属性间相关（共线性检查）

- Ancient Greek：6/15 对 |ρ|≥0.70，最高 rhetorical_naturalness–stylistic_consistency ρ=0.9460
- Classical Chinese：10/15 对 |ρ|≥0.70，最高 classical_naturalness–modern_trace ρ=-0.9805
- Latin：6/15 对 |ρ|≥0.70，最高 rhetorical_naturalness–stylistic_consistency ρ=0.9547

完整 45 对（3 语言 × 15 对）见 `p6/analysis/attribute_pairwise_correlation.csv`。

## 7. 给 P5 的使用建议

- 本次没有语言通过属性门：全部 `attribute_enabled=false`。P5 主提交不应使用属性辅助监督，只能继续使用软标签；如做研究性消融，只能在 900 篇子集上并明确标记为未通过门控的探索结果，不得把同一 E5 子集同时当作最终独立评测。
- `teacher_attributes.csv` 只覆盖这 900 篇训练子集，**不能**当成全训练集属性标注；P5 不能要求 P6 为其余文本补属性。
- 属性分数均为 0–100 均值，另附每属性 `_sd`；`n_valid<3` 的记录标记 `low_n`，P5 可选择丢弃。

## 8. 产物

- `p6/teacher_attributes.csv`
- `p6/analysis/attribute_validation.md`、`p6/analysis/attribute_validation.csv`、`p6/analysis/attribute_validation_full.json`
- `p6/analysis/attribute_pairwise_correlation.csv`
- 原始调用缓存：`p6/cache/E5/<language>.jsonl`（含完整 request/response/usage/raw_response）

