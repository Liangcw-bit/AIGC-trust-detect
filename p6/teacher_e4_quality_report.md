# P6-E4 全训练集软标签生成报告

## 1. 范围与冻结口径

- G1 通过软标签门的语言：Ancient Greek、Classical Chinese、Latin；Tier C 语言（Arabic）未进入 E4。
- 仅使用 `split=train` 唯一文本；每篇 10 次独立调用；一次请求只包含一篇文本；未使用验证集、留出集或测试集。
- 冻结配置：`deepseek-v4.1-flash` / `TP1`；temperature=0.7，top_p=0.95，max_tokens=16，`chat_template_kwargs.enable_thinking=false`。
- G1 阈值与 prompt 均在 E3 前冻结；E4 不按训练集表现重新调 prompt。

## 2. 覆盖与调用可靠性

| 语言 | 文本 | 组 | HWT | LGT | 调用 | 解析成功率 | n_valid 最小/均值 | low_n | 平均 token/次 | p50/p95 token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ancient Greek | 4200 | 700 | 700 | 3500 | 42000 | 100.00% | 10/10.00 | 0 | 514.79 | 499.00/650.00 |
| Classical Chinese | 4200 | 700 | 700 | 3500 | 42000 | 100.00% | 10/10.00 | 0 | 537.42 | 556.00/603.00 |
| Latin | 4200 | 700 | 700 | 3500 | 42000 | 100.00% | 10/10.00 | 0 | 453.76 | 446.00/548.00 |

- 合计 126,000 次调用 / 12,600 篇唯一训练文本；解析成功 126,000 次，解析失败 0 次，HTTP 异常 0 次，截断 0 次。
- `n_valid >= 8` 的文本比例：100.00%（验收要求 ≥95%）。
- E1 的实测平均 token 为 480.56；E4 各语言均值见上表；按阶段预算 120M 与当前实测，E4 实际消耗 63,250,790 tokens。

## 3. 逐语言软标签质量（与官方训练标签的描述性对照）

| 语言 | 预测为 AI 比例 | 平均 p_ai | 与真实标签一致率 | macro-F1（vs 真实标签） | 人类召回 | AI 召回 | 平均多数比例 | 全票一致 | 强反对（≥0.8 且错） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ancient Greek | 68.33% | 0.6154 | 83.67% | 0.7772 | 0.9600 | 0.8120 | 0.8266 | 32.64% | 293 |
| Classical Chinese | 67.00% | 0.5960 | 83.67% | 0.7812 | 1.0000 | 0.8040 | 0.8452 | 41.36% | 318 |
| Latin | 71.86% | 0.6261 | 88.48% | 0.8343 | 0.9986 | 0.8620 | 0.8444 | 37.64% | 205 |

| 范围 | 预测为 AI 比例 | 平均 p_ai | 与真实标签一致率 | macro-F1（vs 真实标签） | 人类召回 | AI 召回 | 平均多数比例 | 全票一致 | 强反对 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | 69.06% | 0.6125 | 85.27% | 0.7970 | 0.9862 | 0.8260 | 0.8387 | 37.21% | 816 |

> E4 训练集保留 1:5 的 HWT:LGT 自然先验；这里的 macro-F1/accuracy 仅作描述性检查，**不能**与 E3 的平衡验证样本直接比较，也不能替代 P2 的独立评测。

### 3.1 关键观察

- 全体预测 AI 比例 69.06%，平均 p_ai=0.6125；E4 文本自然先验中 AI 占 83.33%。
- 全票一致比例 37.21%，平均多数比例 0.8387；低一致性文本可用于 P5 的降权/筛选。
- 强反对（多数比例≥0.8 且与官方标签不一致）共 816 篇；完整记录见 `teacher_soft_labels.csv` 的 `majority_frac`、`teacher_status` 与 `y_true`。

## 4. 验收检查

| 检查 | 结果 |
|---|---|
| 仅 train 文本 | 通过 |
| 无 val/holdout/test 文本 | 通过（按 sample_e4.json 与 texts.jsonl 校验） |
| 无被 G1 关闭的语言 | 通过（Ancient Greek、Classical Chinese、Latin） |
| 每篇 10 次调用 | 通过（12,600 篇 × 10） |
| n_valid>=8 比例 | 100.00%（要求 ≥95%） |
| 解析成功率 | 100.00% |
| E4 token ≤120M | 通过（63,250,790） |
| 全缓存累计 ≤150M | 通过（E4 完成时 72,232,184；最终 73,890,041 tokens，见 p6/audit/token_summary.json） |

## 5. 给 P5 的使用方式

- `teacher_soft_labels.csv`：每行一篇唯一训练文本；`p_ai_raw` 与 `p_ai_smooth` 均可使用，`p_ai_smooth` 为 α=0.5 的 Laplace 平滑；`p_human_smooth=1-p_ai_smooth`。
- `teacher_status`：`ok` / `low_n` / `parse_failed`。主训练建议仅使用 `ok`，其 `n_valid>=8`；低置信/低一致样本可按 `majority_frac` 或 `entropy` 进一步降权。
- 同一 `text_id` 对应同一组 `record_ids`；P5 应按 `text_id` 合并，不要按 20,000 条 pair 记录重复训练同一 HWT 文本。
- 未进入 E4 的 Arabic 仍使用 B0 fallback；不得在 P6 之外自行补造教师标签。
- `teacher_gate.json` 是唯一语言开关来源；E5 之后可能更新 `attribute_enabled` 与 Tier，但 E4 范围不变。

## 6. 产物

- `p6/teacher_soft_labels.csv`（12,600 行 + header）
- `p6/teacher_e4_quality_report.md`、`p6/analysis/teacher_e4_quality_full.json`、`p6/analysis/e4_quality_by_language.csv`
- 原始调用缓存：`p6/cache/E4/<language>.jsonl`（保留完整 request/response/usage/raw_response）

