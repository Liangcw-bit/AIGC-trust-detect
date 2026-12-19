# P6-E7 OOD、错误分析与 B0 互补性（教师侧）

> 本报告只复用 E3 验证集教师预测、`p6/data/texts.jsonl` 中已冻结的文本与训练集分布统计；**不调用 API、不使用 holdout、不接触测试集**。E3/E5 的门控结论不变。

## 1. 结论摘要

- 数据边界：E3 平衡验证集 1200 篇（4 语言 × 300；每语言 150 HWT + 150 LGT）。教师整体 accuracy=0.8600、macro-F1=0.8573、Brier=0.1158、错误 168 篇（错误率 14.00%）。人类类召回=0.9967、AI 类召回=0.7233。
- 语言：soft-label 启用的 3 个语言（Ancient Greek、Classical Chinese、Latin）macro-F1=0.9036；被禁用的 Arabic（Tier C）macro-F1=0.7046。最强语言 Latin（macro-F1=0.9432），最弱 Arabic（macro-F1=0.7046）。Arabic 仅保留 B0 fallback，本报告不改变该决定。
- 错误构成：共 168 篇错误，其中 FP（人类判成 AI）2 篇、FN（AI 判成人类）166 篇；高一致（agreement≥0.8）错误 96 篇，全票一致（10/10）却判错 33 篇。逐语言案例见 `p6/analysis/error_cases.csv`（全部 168 篇，不抽样）。
- 长度/TTR/重复度：长度 <=250 桶仅 7 篇且全为 LGT（macro-F1 NA），251-500 桶 macro-F1=0.8162、>1000 桶=0.9485；TTR Q1_low=0.8672 vs Q4_high=0.8120；rep3 Q1_low=0.8292 vs Q4_high=0.8791。但各桶类别/语言构成不均、rep3 分位阈值退化（Q1_low=773 篇，非等频四分位）且未做显著性检验；这些切片是训练分布定义的内部 OOD 代理，不能当作官方 OOD 测试，也不能用于测试集调参。
- 置信度：全票一致桶 macro-F1=0.9269；6–7/10 桶 macro-F1=0.5494；平票桶 42 篇且全部 y_true=1（LGT），macro-F1 不可定义。低一致样本仍有可用概率信号，建议 P5 在验证集上试降权而非直接丢弃。
- **B0 互补性与 UNK 比例切片：blocked**。当前工作区没有 B0 验证预测与 B0 `vocab.json`，因此未生成 `p6/analysis/teacher_b0_complementarity.csv`，也不编造 UNK 分桶或互补指标；缺失输入、计划字段与解阻方法见 §7 与 `p6/analysis/e7_pending_b0.json`。

## 2. 数据、口径与特征定义

- 预测来源：`p6/teacher_val_predictions.csv`（E3，1,200 篇，全部 `n_valid=10`，`teacher_status=ok`；与 `p6/data/texts.jsonl` 的 val split 一一匹配）。
- 未使用留出集：读取 `texts.jsonl` 时仅保留 train（16800 篇，用于固定分位阈值）和 val（3600 篇，用于本报告）；holdout 3600 篇被丢弃且未进入任何统计。工作区不存在测试集文本。
- 特征定义（冻结，见 `p6/analysis/e7_full.json`）：
  - Greek/Arabic/Latin：小写化后按 Unicode 字母/数字/组合记号连续段切词；TTR = 唯一词数/总词数；`rep3` = 重复 3-gram 占全部 3-gram 的比例。
  - Classical Chinese：无分词器，按单个汉字切分；TTR = 唯一汉字数/总汉字数；`rep3` = 重复汉字 3-gram 占比。
  - TTR/`rep3` 的 Q1–Q4 分位阈值**按语言分别从 train split 计算**（Q1_low≤q1，Q4_high>q3；TTR 越高越多样，rep3 越高越重复）。
- 长度桶固定为 `<=250`、`251-500`、`501-1000`、`>1000` 字符（使用冻结的 `n_chars`）。
- 置信度桶：`unanimous_10of10`（10/10）、`high_8to9of10`（8–9/10）、`medium_6to7of10`（6–7/10）、`tie_5of10`（5:5）。
- 错误定义与既有 `teacher_error_cases.csv` 一致：`majority_label != y_true`；带完整上下文字段的 168 篇明细在 `analysis/error_cases.csv`。
- E5 属性全部门控失败（`attribute_enabled=false`），本报告不做属性切片或属性结论。

## 3. 总体与语言切片

| 范围 | 文本数 | HWT | LGT | accuracy | macro-F1 | recall_0 | recall_1 | 错误率 | 错误数 | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | 1200 | 600 | 600 | 0.8600 | 0.8573 | 0.9967 | 0.7233 | 14.00% | 168 | 0.1158 |
| Ancient Greek | 300 | 150 | 150 | 0.8733 | 0.8717 | 0.9867 | 0.7600 | 12.67% | 38 | 0.1109 |
| Arabic | 300 | 150 | 150 | 0.7267 | 0.7046 | 1.0000 | 0.4533 | 27.33% | 82 | 0.2044 |
| Classical Chinese | 300 | 150 | 150 | 0.8967 | 0.8956 | 1.0000 | 0.7933 | 10.33% | 31 | 0.0866 |
| Latin | 300 | 150 | 150 | 0.9433 | 0.9432 | 1.0000 | 0.8867 | 5.67% | 17 | 0.0613 |
| 启用语言合计（3） | 900 | 450 | 450 | 0.9044 | 0.9036 | 0.9956 | 0.8133 | 9.56% | 86 | 0.0863 |
| 禁用语言合计（Arabic） | 300 | 150 | 150 | 0.7267 | 0.7046 | 1.0000 | 0.4533 | 27.33% | 82 | 0.2044 |

- E3 为每语言 150 HWT/150 LGT 的平衡验证，accuracy 不是自然先验（train 为 1:5）下的部署估计；跨语言比较应看 macro-F1 与两类召回。
- 角色差异：HWT 切片错误率 0.33%（人类被判 AI），LGT 切片错误率 27.67%（AI 被判人类）。教师对 AI 类的漏检（FN=166）远多于对人类类的误报（FP=2），硬多数决策明显偏向人类类；这与 E4 自然先验下 recall_1 低于 recall_0 的方向一致，P5 应使用 p_ai_smooth 保留概率信号。

## 4. 长度、TTR 与重复度切片

### 4.1 字符长度

| 长度桶 | 文本数 | HWT | LGT | accuracy | macro-F1 | recall_0 | recall_1 | 错误率 | 错误数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <=250 | 7 | 0 | 7 | 0.2857 | NA | NA | 0.2857 | 71.43% | 5 |
| 251-500 | 277 | 132 | 145 | 0.8195 | 0.8162 | 1.0000 | 0.6552 | 18.05% | 50 |
| 501-1000 | 683 | 356 | 327 | 0.8521 | 0.8469 | 0.9944 | 0.6972 | 14.79% | 101 |
| >1000 | 233 | 112 | 121 | 0.9485 | 0.9485 | 1.0000 | 0.9008 | 5.15% | 12 |

### 4.2 TTR 分位桶（按语言训练分布）

| TTR 桶 | 文本数 | HWT | LGT | accuracy | macro-F1 | recall_0 | recall_1 | 错误率 | 错误数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q1_low | 364 | 257 | 107 | 0.9011 | 0.8672 | 0.9961 | 0.6729 | 9.89% | 36 |
| Q2 | 272 | 122 | 150 | 0.8713 | 0.8713 | 0.9918 | 0.7733 | 12.87% | 35 |
| Q3 | 282 | 109 | 173 | 0.8440 | 0.8432 | 1.0000 | 0.7457 | 15.60% | 44 |
| Q4_high | 282 | 112 | 170 | 0.8121 | 0.8120 | 1.0000 | 0.6882 | 18.79% | 53 |

### 4.3 重复 3-gram 分位桶（按语言训练分布）

| rep3 桶 | 文本数 | HWT | LGT | accuracy | macro-F1 | recall_0 | recall_1 | 错误率 | 错误数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q1_low | 773 | 329 | 444 | 0.8292 | 0.8292 | 1.0000 | 0.7027 | 17.08% | 132 |
| Q2 | 64 | 24 | 40 | 0.9219 | 0.9195 | 1.0000 | 0.8750 | 7.81% | 5 |
| Q3 | 64 | 25 | 39 | 0.9063 | 0.9048 | 1.0000 | 0.8462 | 9.38% | 6 |
| Q4_high | 299 | 222 | 77 | 0.9164 | 0.8791 | 0.9910 | 0.7013 | 8.36% | 25 |

- 特征阈值（每语言 train split）：

| 语言 | train 篇数 | TTR q1/q2/q3 | rep3 q1/q2/q3 |
| --- | --- | --- | --- |
| Ancient Greek | 4200 | 0.694096 / 0.744273 / 0.787879 | 0 / 0 / 0.008772 |
| Arabic | 4200 | 0.880327 / 0.915374 / 0.948905 | 0 / 0 / 0 |
| Classical Chinese | 4200 | 0.592025 / 0.639225 / 0.679889 | 0 / 0.004902 / 0.011554 |
| Latin | 4200 | 0.782376 / 0.836879 / 0.876839 | 0 / 0 / 0 |

- 分桶非等频说明：TTR 桶为 Q1_low=364、Q2=272、Q3=282、Q4_high=282；rep3 桶为 Q1_low=773、Q2=64、Q3=64、Q4_high=299。rep3 的分位阈值在多数语言退化为 0（见上表），因此 Q1_low 集中了大量文本；这些是按 train 阈值得到的真实分桶，不能当作等频四分位解读。
- 逐语言 × 长度/TTR/rep3/置信度的交叉切片见 `p6/analysis/ood_slices.csv`（维度名 `language_x_*`），各单元格样本量较小，仅作探索性参考。

## 5. 置信度与一致性切片

| 一致度桶 | 文本数 | HWT | LGT | accuracy | macro-F1 | recall_0 | recall_1 | 错误率 | 错误数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unanimous_10of10 | 660 | 499 | 161 | 0.9500 | 0.9269 | 1.0000 | 0.7950 | 5.00% | 33 |
| high_8to9of10 | 297 | 81 | 216 | 0.7879 | 0.7738 | 0.9877 | 0.7130 | 21.21% | 63 |
| medium_6to7of10 | 201 | 20 | 181 | 0.6418 | 0.5494 | 0.9500 | 0.6077 | 35.82% | 72 |
| tie_5of10 | 42 | 0 | 42 | 1.0000 | NA | NA | 1.0000 | 0.00% | 0 |

- 平票桶 42 篇全部为 LGT（y_true=1），缺少人类类，因此 macro-F1/recall_0 为 NA；accuracy 不宜单独解读。
- 高一致错误说明“教师重复采样一致”不等于“正确”；E6 已给出按 majority_frac 降权的验证集实验建议，本报告不修改任何标签。

## 6. 错误案例

逐语言错误数：

| 语言 | 文本数 | 错误数 | 错误率 | FP（人类→AI） | FN（AI→人类） | 高一致错误 | 全票一致错误 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ancient Greek | 300 | 38 | 12.67% | 2 | 36 | 21 | 8 |
| Arabic | 300 | 82 | 27.33% | 0 | 82 | 51 | 18 |
| Classical Chinese | 300 | 31 | 10.33% | 0 | 31 | 17 | 4 |
| Latin | 300 | 17 | 5.67% | 0 | 17 | 7 | 3 |
| ALL | 1200 | 168 | 14.00% | 2 | 166 | 96 | 33 |

以下每语言每种错误类型展示最多 2 个“最自信”的错误（FP 按 p_ai 降序、FN 按 p_ai 升序；其余全部 168 条见 CSV）。

| 语言 | 类型 | y_true | pred | p_ai | agreement | n_chars | heuristic_tags | 摘要 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ancient Greek | FP_human_as_AI | 0 | 1 | 0.8000 | 0.8000 | 662 | high_rep3;high_conf_error | οὐδὲν δὲ διαλυτὸν ἀσύνθετον, ἀλλὰ πάντως σύνθετον. ἑαυτὸν δεύτερός ἐστι καὶ σύνθ… |
| Ancient Greek | FP_human_as_AI | 0 | 1 | 0.6000 | 0.6000 | 645 | low_ttr;high_rep3;low_agreement | τρεπτικὸν καὶ μεταβολικόν, κατὰ μέρος δὲ τὰ μὲν προηγούμενα αὐτοῦ καὶ τὰ μέσα ἐσ… |
| Ancient Greek | FN_AI_as_human | 1 | 0 | 0.0000 | 1.0000 | 672 | high_ttr;low_rep3;high_conf_error;unanimous_but_wrong | Περὶ μὲν οὖν τῶν ἄστρων καὶ τῶν κατ᾽ οὐρανὸν περιόδων πολλοὶ γεγράφασι, καὶ ἡμεῖ… |
| Ancient Greek | FN_AI_as_human | 1 | 0 | 0.0000 | 1.0000 | 588 | low_ttr;low_rep3;high_conf_error;unanimous_but_wrong | Περὶ μὲν οὖν τῆς φύσεως τῶν δένδρων καὶ τῆς γονιμότητος ἐν τῇ νήσῳ καὶ τοῖς ὄρεσ… |
| Arabic | FN_AI_as_human | 1 | 0 | 0.0000 | 1.0000 | 549 | high_ttr;low_rep3;high_conf_error;unanimous_but_wrong | فَإنْ دَعُوا بِكَ تَحْمِيْهَا فَمَا ظَلَمُوا لِقُدْسِ حَرْبٍ لَهُ هَامٌ تُجِيرُ … |
| Arabic | FN_AI_as_human | 1 | 0 | 0.0000 | 1.0000 | 388 | low_rep3;high_conf_error;unanimous_but_wrong | أَسَيِّدَ قَومي والّذي إن نَقَصتُهُ فَلَستُ أُوَفّي ما تَدينُ بِهِ كَفّي شَمائِل… |
| Classical Chinese | FN_AI_as_human | 1 | 0 | 0.0000 | 1.0000 | 304 | high_ttr;low_rep3;high_conf_error;unanimous_but_wrong | 刘曜，字永明，新兴人也。幼而嶷然，有异相。身长九尺三寸，垂手过膝，目有赤光，须髯不过百余根，而皆长五尺。少孤，见养于刘渊。及长，性拓落高亮，与众不群。读书志于广… |
| Classical Chinese | FN_AI_as_human | 1 | 0 | 0.0000 | 1.0000 | 477 | low_rep3;high_conf_error;unanimous_but_wrong | 马援字文渊，扶风茂陵人也。少有大志，不事章句。尝受《齐诗》，意不能守，乃辞况，欲就边郡田牧。况曰：“汝大才，当晚成。良工不示人以朴，且从所好。”会况卒，援行服期… |
| Latin | FN_AI_as_human | 1 | 0 | 0.0000 | 1.0000 | 934 | high_ttr;low_rep3;high_conf_error;unanimous_but_wrong | Imperator, postquam vim apertam frustra adhibuerat neque ullo modo aggeribus aut… |
| Latin | FN_AI_as_human | 1 | 0 | 0.0000 | 1.0000 | 1155 | long_text;low_ttr;low_rep3;high_conf_error;unanimous_but_wrong | Dixit Iesus discipulis suis: Cavete a falsis prophetis, qui veniunt ad vos in ve… |

**关于可解释类别**：`error_cases.csv` 的 `heuristic_tags` 只包含可从文本/数值客观计算的代理标签（`short_text`、`long_text`、`low_ttr`/`high_ttr`、`low_rep3`/`high_rep3`、`high_conf_error`、`unanimous_but_wrong`、`low_agreement`、`tie_predicted_AI`）。计划中的语义类别（专名、现代词、高 UNK、风格模仿、疑似标签噪声）需要人工阅读或额外资源；`manual_category` 留空，**未自动编造语义标注**。高 UNK 也因缺少 `vocab.json` 而阻塞（见 §7）。

## 7. 与 B0 的互补性（blocked）

- 目标：在相同 1,200 条 E3 验证文本上比较教师与 B0 的错误重叠，并计算 UNK 比例切片、Spearman 相关和条件准确率（不拟合融合）。
- 阻塞原因：P6 工作区只有 `data/`、`p6/`、方案文档和 `try_api.py`；没有 B0 验证预测，也没有 B0 `vocab.json`/分词器产物。因此 **`p6/analysis/teacher_b0_complementarity.csv` 未生成**，以免伪造数据；`p6/analysis/e7_pending_b0.json` 记录了缺失输入与解除阻塞的步骤。
- 补跑所需输入（只允许 val，不得使用 holdout/test）：
  1. B0 在相同 1,200 个 E3 `text_id` 上的预测：`text_id, language, split, y_true, pred_b0, p_ai_b0/score`；
  2. B0 词表（如 `vocab.json`）：用于 UNK 比例 = 文内未登录词数/总词数，按 train 分布分桶 `0`、`0-5%`、`5-10%`、`>10%`。
- 补跑后计划输出列：`text_id, language, group_id, y_true, teacher_pred, teacher_p_ai, b0_pred, b0_p_ai, teacher_correct, b0_correct, overlap_category`；其中 `overlap_category` ∈ `{both_correct, teacher_wrong_b0_right, teacher_right_b0_wrong, both_wrong}`。
- 计划条件准确率与相关：Spearman(teacher p_ai, B0 score)；P(teacher correct | B0 wrong)、P(B0 correct | teacher wrong)；四格错误重叠计数；互补增益只做占位统计，不拟合融合权重。
- 这些步骤不需要教师 API 调用，但需要 P3/P4 的 B0 产物与词表；当前无法执行。

## 8. 限制与 OOD 说明

- **无生成器字段**：`texts.jsonl` 只有 `text_id/group_id/language/split/side/y_true/text/n_chars/record_ids`，没有生成器/模型/来源字段，因此无法做真正的 leave-one-generator-out（LOO）；本报告只能做语言/长度/多样性/重复度/角色/置信度切片，是内部 OOD 代理，不等于官方 OOD 测试。
- E3 是平衡验证集（150 HWT + 150 LGT/语言），且仅 1,200 篇；切片样本量小、未做多重比较/显著性检验，桶间差异应视为探索性描述。
- 长度、TTR、rep3 的阈值虽固定在 train 分布上，但仍可能与其他因素（语言、题材、组结构）混杂，不能解释为因果。
- 无 `manual_category` 语义标注、无 UNK 切片、无 B0 预测；这些是明确未完成且已记录为 blocked/待人工的部分。
- 本报告不使用 holdout 或测试集；p5/p7 若希望在这些切片上评估 B0/学生，应复用同一冻结阈值并在验证集上进行。

## 9. 对 P5/P7/P2 的建议

1. P5 继续只在 3 个 `soft_label_enabled` 语言上使用教师软标签；Arabic 保持 B0 fallback，不得补造教师标签。E7 显示 Arabic macro-F1 明显更弱，不应因 KD-X 预案而放宽门控。
2. 使用 `p_ai_smooth` 软标签而非只依赖 `majority_label`：E7 显示硬多数决策明显偏向人类类（recall_0=0.9967 vs recall_1=0.7233，FP=2/FN=166）。同时不丢弃低一致样本：结合 E6，在 P5 **验证集**上比较“全量 / 低 majority_frac 降权 / 只用高一致”三档；最终权重/阈值由 P5 验证集与 P7 冻结，不能看测试集。
3. 把本报告的 `length_bucket`、`ttr_quartile`、`rep3_quartile` 阈值与 `ood_slices.csv` 作为诊断切片；P7/P2 可在同一验证集上对 B0/学生做切片报告，用于误差分析，但不应据此反复调参。
4. 待 P3/P4 提供 B0 验证预测与 `vocab.json` 后，运行 §7 的互补性补跑并生成 `teacher_b0_complementarity.csv`；在拿到这些产物前，P7/P2 不应假设 P6 已有互补性结论。
5. 语义错误类别（专名/现代词/风格模仿/疑似标签噪声）由人工复核 `error_cases.csv` 的 `manual_category` 补全；在补全前只能使用 `heuristic_tags`。

## 10. 产物与复现

- `p6/analysis/ood_error_analysis.md`（本报告）
- `p6/analysis/ood_slices.csv`（全部切片：语言、长度、TTR、rep3、角色、置信度、门控分组及 `language_x_*` 交叉）
- `p6/analysis/error_cases.csv`（168 篇错误，含文本摘要与启发式标签；`manual_category` 留空）
- `p6/analysis/e7_pending_b0.json`（B0 互补性与 UNK 切片 blocked 的输入/输出契约）
- `p6/analysis/e7_full.json`（阈值、全部切片数值、错误汇总与门控信息）
- `p6/analysis/teacher_b0_complementarity.csv`：**blocked，未生成**
- 复现：在仓库根目录运行 `node p6/scripts/analyze_e7.mjs`（无 API 调用；不读取 holdout 统计）。
