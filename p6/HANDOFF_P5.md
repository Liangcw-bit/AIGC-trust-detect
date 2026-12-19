# P6 → P5 交接说明（软标签、置信度与组内排序）

> **状态**：E0–E7、E9 已完成；E8（KD-X）默认关闭；教师调用已结束（147,207 次 / 73,890,041 tokens，剩余 76,109,959 tokens），不再发起 API 调用。P6 未使用测试集，也未使用 holdout；**不要用测试集或 holdout 调参**。本文件只交接 P6 已冻结、可复现的产物。

## 1. 一句话结论

P5 主训练只在 **Ancient Greek、Classical Chinese、Latin** 三个 `soft_label_enabled` 语言上使用 `p6/teacher_soft_labels.csv`；**Arabic 使用 B0 fallback**，不要补造教师标签。E5 属性门全部失败（`attribute_enabled=false`），不要使用属性辅助监督。软标签优先使用 `p_ai_smooth`（概率目标），不要只依赖硬多数 `majority_label`；低一致样本建议在 **P5 自己的验证集**上比较降权/筛选，最终权重由 P5 验证集决定。

## 2. 语言门控（唯一依据：`p6/teacher_gate.json`）

| 语言 | Tier | soft_label_enabled | attribute_enabled | attribute_status | E3 macro-F1 | 95% CI | recall_0 | recall_1 | 未通过原因 |
|---|---|---:|---:|---|---:|---|---:|---:|---|
| Ancient Greek | B | true | false | failed | 0.8717 | [0.8306, 0.9062] | 0.9867 | 0.7600 | attr: usable_attributes 2 < 3 |
| Arabic | C | false | false | not_eligible | 0.7046 | [0.6570, 0.7532] | 1.0000 | 0.4533 | ai_recall 0.4533 < 0.5000 |
| Classical Chinese | B | true | false | failed | 0.8956 | [0.8607, 0.9263] | 1.0000 | 0.7933 | attr: usable_attributes 0 < 3 |
| Latin | B | true | false | failed | 0.9432 | [0.9161, 0.9700] | 1.0000 | 0.8867 | attr: usable_attributes 2 < 3 |

- G1 软标签门（E3 前冻结）：Greek/Classical Chinese/Latin 通过；Arabic 仅因 `ai_recall 0.4533 < 0.50` 未过（其余 G1 条件均满足）。Arabic 仍可用于负面结果与 OOD 分析，但**不得进入 E4/P5 的 KD 监督**。
- E5 属性门：Greek/Latin 各有 2 个可用属性（`syntactic_regularity`、`stylistic_consistency`），Chinese 0 个，均 `< 3`，因此全部 `attribute_enabled=false`。Arabic 未进入 E5，仍为 Tier C。属性方向/阈值在 E5 前冻结，未做事后调整。
- E4 范围：仅 3 个启用语言的 `split=train` 唯一文本，共 12,600 篇；**不因 E5 失败而改变 E4 软标签范围**。
- 如果代码需要语言开关，**只读 `teacher_gate.json`**（或 `teacher_soft_labels.csv` 的 `teacher_gate`/`gate_tier` 字段并核验 gate），不要自行维护另一套语言列表或手改 gate。

## 3. P5 应读取的主文件与字段

**主文件：`p6/teacher_soft_labels.csv`**（12,600 行 + header；仅 train；无 val/holdout/test 行）

- 覆盖：Ancient Greek / Classical Chinese / Latin 各 4,200 篇 = 各 700 个 group ×（1 HWT + 5 LGT）；每篇 10 次调用且全部 `teacher_status=ok`（`n_valid=10`、`n_requested=10`、`n_attempts=10`）。
- 列（完整字段）：
  `text_id, language, group_id, record_ids, side, y_true, split, n_chars, n_requested, n_attempts, n_valid, n_ai, p_ai_raw, p_ai_smooth, p_human_smooth, majority_label, majority_frac, entropy, teacher_status, prompt_id, prompt_sha, model, teacher_gate, gate_tier`
- 软标签口径：
  - `p_ai_raw = n_ai / n_valid`（经验 AI 概率）。
  - `p_ai_smooth = (n_ai + 0.5) / (n_valid + 1)`（Laplace α=0.5 平滑；例：`n_ai=9, n_valid=10 → 0.8636`）。
  - `p_human_smooth = 1 - p_ai_smooth`。
  - `entropy` 为归一化熵；`majority_label`/`majority_frac` 为硬多数决策与一致度。
  - 这些列是同一篇唯一文本的聚合结果，不是 20,000 条 pair 记录级标签。

**使用规则（请逐条遵守）**

1. **按语言过滤**：只用 `soft_label_enabled=true`；也可直接过滤 `teacher_gate=soft_label_enabled` / `gate_tier in {A,B}`，但以 `teacher_gate.json` 为准。
2. **优先概率软标签**：主损失建议对 `p_ai_smooth` 做 BCE/KL/软交叉熵（温度、权重、损失形式由 P5 自行决定）。理由：E3/E7 显示教师硬多数显著偏向人类类（整体 `recall_0=0.9967` vs `recall_1=0.7233`；FP=2、FN=166）；只用 `majority_label` 会放大这一偏置，`p_ai_smooth` 保留了 AI 概率信号。阈值/权重必须在 P5 验证集上选。
3. **不要重复计算 HWT**：`text_id` 是唯一文本 ID；同一 HWT 在 20,000 条 pair 记录中出现 5 次（其 `record_ids` 为分号分隔的 5 个 id）。训练时按 `text_id`/`group_id` 对齐，不要把同一篇 HWT 按 5 条记录重复计权。`groups.jsonl` 给出每个 group 的 `hwt_text_id`、`record_ids`、`lgt_text_ids`。
4. **保持组级划分**：同一 `group_id`（1 HWT + 5 LGT）不能跨 train/val 泄漏。P6 的 train/val/holdout 已是 group 级划分；P5 的本地验证请使用 P6 的 `split=val`（3,600 篇）或自己的训练内划分，**不能碰 holdout/test**。
5. **Arabic**：`teacher_gate` 为 `disabled`、Tier C；P5 继续使用 B0 fallback，不使用任何教师软标签；不要用 E3 的 Arabic 预测补造训练标签。
6. **属性**：`attribute_enabled=false`（全部语言）。`p6/teacher_attributes.csv` 仅覆盖 900 篇 E5 子集（3 语言），**不是全训练集属性标注**；不要作为主监督，最多在 900 篇上做明确标注为未过门控的研究性消融，且不能把同一子集当最终独立评测。
7. **E4 与 E3 不可直接比**：E4 保持 train 自然 1:5 HWT:LGT 先验，E3 是每语言 150 HWT + 150 LGT 的平衡验证；E4 的 accuracy=0.8527、macro-F1=0.7970 仅是描述性检查，不能与 E3 的 0.8573 直接比较，也不能替代 P2 的独立评测。

## 4. 教师质量、置信度与采样次数的证据（P5 调参依据）

### 4.1 E3 验证集（平衡，1,200 篇）

- 整体：macro-F1 **0.8573**、accuracy 0.8600、`recall_0=0.9967`、`recall_1=0.7233`、Brier 0.1158、ECE 0.1619（10 桶，基于 `p_ai_raw`）；错误 168 篇（错误率 14.00%）= FP 2 + FN 166。
- 启用 3 语言合计：macro-F1 **0.9036**、accuracy 0.9044、错误 86 篇；Arabic（Tier C）：macro-F1 0.7046、错误 82 篇。
- 高一致错误：`agreement≥0.8` 的错误 96 篇；全票 10/10 却判错 33 篇；说明重复采样一致不等于正确，也支持使用概率软标签而非只看硬多数。
- 置信度桶（E3）：全票一致 macro-F1 0.9269；high (8–9/10) 0.7738；medium (6–7/10) 0.5494；平票 5:5 共 42 篇且全部 `y_true=1`（LGT），macro-F1 不可定义（分母缺人类类），其 accuracy=1.0 不应作性能证据。完整分桶见 `p6/analysis/validation_uncertainty_buckets.csv`。

### 4.2 E4 训练集软标签（自然先验，12,600 篇）

- 全部 `teacher_status=ok`；与真实标签一致率 0.8527、macro-F1 0.7970、平均多数比例 0.8387、全票一致 37.21%；强反对（多数比例≥0.8 且判错）816 篇（6.48%）。
- 分语言描述性 macro-F1：Greek 0.7772、Chinese 0.7812、Latin 0.8343。E4 分桶见 `p6/analysis/e4_uncertainty_buckets.csv`：全票一致一致率 0.9458、high 0.8619、medium 0.6709、tie 0.9793（tie 桶对真实标签的 macro-F1 仅 0.4948）。
- `teacher_status`：E4 全部为 `ok`；`low_n`/`parse_failed` 逻辑仍保留，若未来产物出现应按既有口径跳过或降权，不要补造。

### 4.3 采样次数与成本（E6）

- E3 平衡验证 macro-F1：m=6 **0.8604**、m=8 **0.8602**、m=10 **0.8573**（非单调）；Brier：0.1201 / 0.1167 / 0.1158；8→10 的 Δmacro-F1 = **-0.0029**（Greek +0.0028、Chinese 0.0000、Latin -0.0033；ALL 还含 Arabic -0.0124），新增约 25,200 次调用 / 12,494,300 tokens（按 E4 全量训练口径）。
- k=10 是 E2/E3 前冻结并已在 E4 实际付费完成的设置；**不要为了“提高 macro-F1”追加采样**，E6 不支持该收益；E4 软标签不因 E6 改变。
- 建议在 P5 **验证集**上比较三档（不碰测试集）：
  1. 全部 12,600 篇；
  2. 对 `majority_frac≤0.6` 或高 `entropy` 样本降权/掩码；
  3. 只用全票一致 + 高一致（`majority_frac≥0.8`）。
  选择哪档由 P5 验证结果决定，E6 不替 P5 指定损失权重；不建议直接丢弃全部低一致样本（其中仍有概率信号）。

### 4.4 E7 误差诊断（仅用于理解/误差分析，不用于测试调参）

- 错误集中在 AI→人类（FN=166）；Greek 38、Arabic 82、Chinese 31、Latin 17。高一致错误 96、全票一致却错 33。
- 长度/TTR/重复度切片仅为训练分布定义的内部 OOD 代理：长度 ≤250 仅 7 篇（全 LGT，macro-F1 NA），251–500 macro-F1 0.8162，>1000 0.9485；TTR Q1_low 0.8672 vs Q4_high 0.8120；rep3 Q1_low 0.8292 vs Q4_high 0.8791（rep3 分位阈值退化、桶非等频）。样本量小且与语言/题材混杂，不能作为硬规则或测试调参依据。
- `p6/analysis/error_cases.csv` 有 168 篇错误及 `heuristic_tags`；`manual_category` **留空**（语义类别需人工复核，尚未完成）。可用于误差分析或训练集内的诊断性分层，但不要据此改真实标签。

## 5. E6 组内排序信号（训练集探索性）

- 文件：`p6/teacher_group_pairs.csv`（10,500 行 + header = 2,100 group × 5 LGT；仅 E4 训练集 3 语言）。
- 字段：`group_id, language, hwt_text_id, lgt_text_id, p_ai_hwt, p_ai_lgt, gap, ordering_correct, split, tie, hwt_teacher_status, lgt_teacher_status`；`gap = p_ai_lgt - p_ai_hwt`，`ordering_correct = gap > 0`，`tie = gap == 0`。
- 结果：pair 级排序正确率 **0.9616**、非平票正确率 0.9880、平票率 0.0267；全部 5 对都正确的组比例 0.8386；分语言 0.9431 / 0.9669 / 0.9749（Greek/Chinese/Latin）。E3 验证集 600 对（每组仅 1 个 LGT）对照正确率 0.9350。
- 使用方法：只作为**探索性**的 `L_rank` / pairwise hinge 辅助信号（训练集内构造），不是官方指标；P5 若启用，必须在验证集上选权重/超参。**必须按 `group_id` 分组处理，避免同一 HWT 与 5 个 LGT 的重复计数/泄漏**；不要从验证/测试集构造组对。

## 6. 交付清单与边界

P5 可直接读取：

- `p6/teacher_gate.json`（**唯一语言开关**，含逐语言原因与 Tier）
- `p6/teacher_soft_labels.csv`（12,600 行；`p_ai_smooth`/`p_human_smooth` 为主）
- `p6/teacher_attributes.csv`（900 行子集，**仅研究性/未过门控**）
- `p6/teacher_group_pairs.csv`（10,500 行训练组对，探索性排序）
- `p6/analysis/stability.md`、`validation_uncertainty_buckets.csv`、`e4_uncertainty_buckets.csv`、`sampling_cost_benefit.csv`
- `p6/analysis/ood_error_analysis.md`、`ood_slices.csv`、`error_cases.csv`
- `p6/analysis/attribute_validation.md`、`p6/audit/e9_audit.json`、`p6/audit/token_summary.json`（审计/预算参考）

硬边界：

1. 不调用教师 API（P6 已结束全部调用；缓存是唯一教师记录）；不自行补造教师标签。
2. 不使用测试集；不使用 holdout（holdout 由 P7/P2 按协议保留作单次最终评估）。P5 调参只在 train/val 上进行。
3. 不修改 `p6/teacher_gate.json`、`teacher_config.json`、prompt/模型/哈希或任何 P6 产物；如需核对，重跑离线聚合（见 `p6/run_p6.md`），不要重跑 API。
4. B0 互补性/UNK 切片 **blocked**：工作区没有 B0 的验证预测与 `vocab.json`，`p6/analysis/teacher_b0_complementarity.csv` **未生成**，不要假设该结论已存在；输入契约见 `p6/analysis/e7_pending_b0.json`。
5. 最终是否把教师软标签用于提交、使用哪种损失/权重，是 P5 在 G2/P5 验证上的决定；P6 的 G1 只是教师可靠性门，不保证 KD 收益；P5 必须与 B0 基线和 P2 独立评测对照。
