# Task 2 · P2 基线重跑与候选提交（2026-12-22）

[官方规则与提交指南](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/blob/main/shared-tasks/track2.html#L106-L161)。仅供本次 Task 2。未上传 Codabench。本包是 P2 基线，不代替团队 B0/KD 的最终决策。

## 结果

|模型|零阈值 Macro-F1|验证集调阈后|古希腊语|阿拉伯语|古汉语|拉丁语|TN / FP / FN / TP|
|---|---:|---:|---:|---:|---:|---:|---|
|A，seed 42、43、44 各自|97.98%|98.16%|98.62%|96.46%|97.97%|99.60%|584 / 16 / 21 / 2979|
|B，确定性|63.72%|71.45%|61.85%|69.04%|89.46%|50.11%|263 / 337 / 167 / 2833|

以上是同一开发验证集上的结果，阈值也在此选取，并非泛化估计。三次 A 的调阈 Macro-F1 标准差为零，仅反映求解器种子差异。A 并列按固定顺序取 seed 42，阈值 0.06605263471179385。全部四份模型重载后验证分数逐项一致。

- experiments.csv：实验登记。results/validation.metrics.csv：两种阈值、各语言与整体、两类 F1、混淆矩阵、训练与单篇耗时。矩阵行是真值，列是预测，类别顺序 0、1。
- results/split.json：沿用 P2 的临时划分算法，非 P1 正式交付。NFC、折叠空白，按原文绑定 5 篇生成文本。规范化后无完全重复。按语种和原文排序，Python Random(42) 依次洗牌，每语种 700/150/150 组，合计 16800/3600/3600 篇。未排除同作品或相似来源；旧项目曾全量三折探索。本轮不启用团队预留的 holdout。
- A：保留大小写，字符 2–3 gram、非负哈希 524288 维、次线性 TF-IDF，balanced LinearSVC，C=1。B：两类训练字符计数，字符并集及 UNK 加一平滑，平均 log P_G − log P_H。仅训练分区拟合。对验证分数枚举边界，按两类 F1 均值选择全局阈值，严格大于才判 1。
- results/frozen.json：胜出模型、阈值和指纹。results/manifest.json：输入输出指纹。测试文件仅用于独立推理和格式核验；分类器只接收单篇文本，不使用 ID、语种或跨样本统计，不调用 API。无测试真值，不能计算官方 F1。
- prediction.zip：唯一根文件 prediction.json。已检查 7031 个唯一 ID 与原顺序一致，字段仅 id 和整数 label（0 人类，1 生成）。Codabench 在提交期间只反馈格式检查。不要把代码或模型放入预测 ZIP。

## 复现

在 P2 的上级目录放置原始 2_train.json、2_test.json；使用 Python 3.12.4、numpy 1.26.4、scipy 1.13.1、scikit-learn 1.5.2、joblib 1.4.2。在上级目录运行：

```powershell
python P2/baselines.py
python P2/evaluate.py
python P2/predict.py
```

只加载自己生成的 joblib。重跑会刷新模型、计时和预测；如已提交，应先留存原预测及指纹。登记表拒绝同 ID 不同分数。仅复现预测可使用现有模型执行最后一步。

外部评测：参照 results/A-seed42.json 提供唯一 exp_id、owner、config、split_seed、训练文件与划分 SHA256，以及恰好覆盖验证 ID 的 scores 字典（越大越倾向生成）。运行 python P2/evaluate.py C42.json --output P2/results/C42-val.json。P1 正式划分如采用相同 ID 可用 --split 指定；另存评测输出，不与本次基线混用。B0、KD 与融合未收到实际分数，不登记为已评测。
