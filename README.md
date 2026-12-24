# Task 2 · P5 轻量蒸馏学生

**最新候选为 [P5 Style-2](P5_OPTIMIZATION.md)**。已知语言采用字符 SVM 与单篇结构分数融合，验证集分组五折 macro-F1 为 0.98465。未知语言采用结构特征森林，四折留一语言均值 0.7030，梵文效果未知。可通过 `p5.detector` 独立推理。P7 当前入口保持原样。

**2026-12-24 KD 对照** · [CBOW 与 KD 交接、三种子结果与复现命令](P5_HANDOFF.md)

已按 P1 划分重训 P3/P4 的 Character CBOW 和 P2 的字符 SVM。五折验证中，字符 SVM 为 0.9747，分语言 B0 为 0.9044，B0 + K2-high 为 0.9045。KD 增益未通过 G2。[新权重](p5_results/cbow-models/)和[学生结果](p5_results/cbow/)供 P7 复核。请按版本配套使用。

## 2026-12-22 初版参考实验

**初版建议保留 B0，暂不启用 KD-L。** 用 P1 冻结划分、P6 已有教师信号和本地参考 TwinCharLM 完成了三种子验证。分语言 B0 在三个种子上都超过统一阈值和各版 KD 融合。初版运行时 P3/P4 尚未交付，参考权重和阈值只适配本地参考模型。P2、P7 可优先复核分语言阈值。

## 结果与决策

每个种子使用同一批 3,600 篇验证文本，含 600 个原文组。下表是整体二分类 macro-F1 的均值 ± 样本标准差。

| 验证方案 | 42 | 43 | 44 | 平均 ± 标准差 |
|---|---:|---:|---:|---:|
| B0 统一阈值 | 0.8761 | 0.8898 | 0.8874 | 0.8845 ± 0.0073 |
| **B0 分语言阈值** | 0.9108 | 0.9055 | 0.9116 | **0.9093 ± 0.0033** |
| B0 与 K1 硬标签学生融合 | 0.9066 | 0.9060 | 0.9126 | 0.9084 ± 0.0036 |
| B0 与 K2 软标签学生融合 | 0.9052 | 0.9049 | 0.9067 | 0.9056 ± 0.0010 |
| B0 与 K2-light 融合 | 0.9057 | 0.9050 | 0.9098 | 0.9068 ± 0.0026 |

[融合诊断](p5_results/reference/fusion_cv.csv)按语言将验证集的原文组哈希排序，轮流分为五折。每轮用四折选阈值、拟合每语言的标准化逻辑回归，预测剩余一折，再汇总全部折的预测。融合输入为 B0 的损失差和学生的 logit。教师未通过门控的 Arabic 只用分语言 B0。交叉验证只衡量阈值和融合这一步，基础模型选轮已使用验证 CE，结果依然是开发集诊断。分语言阈值能否用于最终预测还取决于是否有可靠的单篇语言信息，禁止从 ID 或其他测试文本推断。

[学生消融](p5_results/reference/summary.csv)另用完整验证集选择统一阈值并在同一集合计分，和上表分开解读。B0 零阈值为 0.8811，调阈值后 0.8887。K1 得 0.8885。K2 全量、低一致降权、高一致筛选依次为 0.8655、0.8677、0.8724。第一轮后补做的 K2-light 得 0.8795。各学生只替换启用语言，Arabic 的 B0 决策固定，枚举学生阈值时计入这部分混淆矩阵。所有判定都用严格大于。KD 没有稳定增益，未通过 G2，未开新 KD-M、未启用排序和属性监督，未使用留出集评估或官方测试集。

## P2 / P7 直接复核

- [实验登记](p5_results/reference/experiments.csv)、[阈值及混淆矩阵](p5_results/reference/metrics.csv)、[配置与文件哈希](p5_results/reference/manifest.json)供独立复核。验证指标已逐项与 scikit-learn 核对。留出集列留空。
- 每个 `val-{seed}.csv.gz` 是一张 3,600 行的 UTF-8 表，按 P1 唯一 `text_id` 对齐。列含 `language,split,y_true,model_version,config_version,L_H,L_G,s,pred_b0`，每个实验另有 `p_s:K2-seed42`、`pred:K2-seed42` 等列。Arabic 的概率为空，预测回退到 B0。P1 文本哈希只用于内部关联。
- 15 个学生 JSON 都标为 `validation_only`。输入为同版本 B0 独立算出的单篇交叉熵，输出 `p_s` 供融合验证，`candidate_label` 供复核，`label` 保持统一阈值 B0。版本不符时报错。语言缺失或未启用时不产生学生概率。P7 应只在通过收益门并冻结后启用学生。
- [本地训练日志和回放报告](p5_results/diagnostics/)包含每轮 CE、显存、单篇回放计时和验证用阈值。回放计时包含校验，未包含上游双字符模型耗时。验证 ZIP 只保存在本地，无需上传。

以下两条命令只需 Python 3.10+ 标准库。示例损失为接口演示值。每次运行选择新的输出目录。

```bash
python3 -m p5.verify p5_results/reference --out runs/check
python3 -m p5.predict p5_results/reference/K2-seed42.json \
  --model-version p5-ref-v1-seed42-epoch10 --language Latin --lh 4.1 --lg 4.0
```

## 用正式 B0 重跑

1. 从已有本地 Git 对象提取 P1/P6 输入，或将 `--root` 指到已有 P1 分支工作树。不要用 P6 的汇总文件 `data/split.json` 替代逐篇清单。P1 划分种子是 `p6-split-v1-2026`，42/43/44 是模型种子。
2. P3/P4 提供 `scores-42.csv`、`scores-43.csv`、`scores-44.csv`。每个文件仅含 16,800 条 train 与 3,600 条 val，每篇恰好一行。必需列为 `text_id,language,split,L_H,L_G,model_version`，接受 `id` 作为 `text_id` 的别名，可选 `s,group_id,y_true` 会核验。损失用完整精度。每种子需有唯一版本。禁止加入 holdout 或 test。应说明 train 特征来自同模型还是按组折外预测，本次参考运行采用前者，存在训练内分数偏乐观的风险。
3. 在仓库根目录用 [依赖清单](requirements-p5.txt) 所列环境执行。实跑环境为 Python 3.10.20、PyTorch 2.6.0+cu124、NumPy 1.26.4、scikit-learn 1.7.2。学生全程 CPU，运行命令不会提交结果。

```bash
mkdir -p .local/p1
git archive 71e0bf3a4eafdce9b59f5853dbdef5832a381198 \
  p1/reports/split.json p1/reports/reference_vocab.json data/texts.jsonl \
  teacher_gate.json teacher_soft_labels.csv | tar -xf - -C .local/p1

python -m unittest discover -s tests -v
python -m p5.run --scores .local/formal_b0 --out runs/formal
python -m p5.verify runs/formal --out runs/formal-check
```

## 本地参考模型与复现

P5 分支创建时清空了原有文件，P1 的上述提交已包含 P6 交接产物。本地参考模型仅用于提前验证。可从头运行下列命令。已有 `.local/reference` 时直接从第二步开始。可按实际环境把 `cuda:0` 改为其他可用设备或 `cpu`。

```bash
python -m p5.reference --out .local/reference --device cuda:0
python -m p5.run --scores .local/reference --out runs/reference
python -m p5.verify runs/reference --out runs/reference-check --reference .local/reference
```

- 参考模型使用 P1 训练词表及规范化文本。左右各 5 字，排除中心，PAD 不参与均值，空白在上下文用 UNK，空白和未知字不作为目标。128 维嵌入，两侧同初始化。H 每篇每轮最多 128 个位置，G 按语言等量均匀抽篇再抽位置，每侧每轮 358,400 个目标。AdamW 学习率 0.001、权重衰减 0.0001、批量 512。以固定验证位置的两侧 CE 之和选共同轮次，三种子均为第 10 轮。最终逐篇按全部有效中心计分。不同设备重训可能有浮点差异。
- `ReferenceScorer.one(text)` 读取本地双模型权重后逐篇返回两个损失。没有可预测字符时返回 `None`，调用方应跳过学生，使用在验证集上较优的常量标签 1 并记录回退。可选的原文回放每种子抽取四语言、两类各一篇。完整概率回放覆盖所有学生与全部验证文本。
- [学生配置](configs/p5.json)使用三项训练集标准化后的特征 `L_H,L_G,L_H-L_G` 和语言独热编码，16 单元 ReLU 隐层，共 129 参数。Adam 全批量 60 轮，学习率 0.01。硬标签 BCE 加 λ 倍加权软标签 BCE，T=1。K1 的 λ 为 0，K2-light 为 0.1，其余为 0.5。低一致版把一致度不超过 0.6 的软标签权重减半，高一致版只对一致度至少 0.8 的样本计算软损失，均按有效权重总和归一化。可选 `rank_weight` 为同组五对 hinge 的均值权重，间隔 1，默认 0。
- 仅使用 P6 门控文件准许的 Ancient Greek、Classical Chinese、Latin，共 12,600 条训练软标签 `p_ai_smooth`。不读取 E3 验证教师预测或 E5 属性表。G0 依据是 P6 记录的书面答复转述，原始邮件附件未随分支提供。未新增 API 调用。

## 提交边界

[官网测试指南](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track2#testing-guidelines)于 2026-12-21 公告测试集发布，截止为 12 月 25 日 23:59 UTC−12，即北京时间 12 月 26 日 19:59。由 P7 使用团队登记账号向 [Codabench](https://www.codabench.org/competitions/19021/) 提交。每篇独立预测，ZIP 根目录只能有 `prediction.json`，JSON 数组每项只含原始 `id` 与整数 `label`。分数 1 仅表示格式通过，截止前最后一次提交生效。**本仓库的演练包使用验证 ID，禁止作为测试提交。**
