# P5 → P2 / P7 · 2026-12-24

**建议保持 KD 关闭。** 在 P1 的同一划分上，P2 字符 SVM 的统一阈值表现最好，建议 P7 作为已知语言的提交候选独立复核。若沿用原方案的双字符模型，使用分语言 B0，保留已有的高 OOV 路由。以下结果仅用于开发决策，均未对官方测试集推理，未对 P1 留出集打分。

## 为什么重训

本轮获取了 P2 `b38d70a`、P3/P4 `246faad`、P7 `08f603f`，P1 `71e0bf3` 和 P6 `698361a` 未变。P7 分支采用上一版 P5 参考模型。P3/P4 发布的是一组 seed 42 的 Character 与 Structure 权重，训练划分与 P2 一致。P1/P6 的分组方法不同。

[分组核对](p5_results/cbow-models/alignment.json)显示，P1 的 600 个验证组有 429 个属于 P2 和 P3/P4 的训练组，只有 94 个同属原验证集，另 77 个在原内部留出集。直接套用其权重会让 2,574 条 P1 验证文本参与上游训练。核对依据为原文组和原始记录 ID，训练与评分只使用 P1 train 和 val。P1 文本哈希在空白折叠前关联，折叠后再检查跨组重复。

- 在 P1 的 16,800 篇训练文本上重建含空格的 7,823 项词表。直接调用 P3/P4 的 `DocumentDataset`、`LocalCBOW` 和 `document_losses`，左右 5 字分开池化，64 维共享嵌入，四篇一批，G 每组每轮轮换一篇。每个种子训练 10 轮，按两侧验证 CE 等权选轮，均选第 10 轮。此次只评估 Character 输入，未用其原始权重或 Structure 权重。
- 按 P2 的 A 配置在 P1 上重拟合字符 2–3 gram 哈希 TF-IDF + balanced LinearSVC。三个种子仅变化求解器随机性，验证预测相同。P2 原始模型和本轮对照不可互换。
- P5 [配置](configs/cbow-p1.json)保留上一轮 K1/K2，新增 K1-rank、K2-light-rank 这组消融。排序损失为组内五对平均 hinge，间隔 1，权重 0.1。P6 仅使用三语言 12,600 个训练目标，Arabic 禁用学生，所有属性损失关闭。未新增 API 调用。学生的训练分数来自在同一 train 上拟合的 B0，可能存在训练内偏差。

## 同口径验证

在 3,600 篇验证文本中按语言将原文组分为五折，每次四折拟合阈值或融合参数，剩下一折仅预测。各折预测汇总后计算整体 macro-F1，下表为 42/43/44 的均值 ± 样本标准差。五折只覆盖校准及融合，CBOW 选轮已用验证 CE。结果不代表独立留出集或未知语言表现。

| 方法 | 验证 macro-F1 |
|---|---:|
| P2 A 统一阈值 | **0.9747 ± 0.0000** |
| P2 A 分语言阈值 | 0.9745 ± 0.0000 |
| A + B0 | 0.9718 ± 0.0020 |
| A + B0 + K2-high | 0.9721 ± 0.0018 |
| Character B0 统一阈值 | 0.8902 ± 0.0033 |
| Character B0 分语言阈值 | 0.9044 ± 0.0011 |
| B0 + K1-rank | 0.9049 ± 0.0027 |
| B0 + K2-high | 0.9045 ± 0.0027 |

[分语言与增益](p5_results/cbow-review/cv_summary.csv)中的 K 系列代表 B0 与学生的分语言逻辑回归融合，A+K 系列还包含 A 的决策分数。无学生的语言沿用同组对照。最好的蒸馏组合 K2-high 对 B0-lang 仅增加 0.00012，三次仅一次胜出，未达到 G2。加入 A 后同样没有证据支持启用 KD。未根据测试样本或测试统计选择方案。

- [P2 复核表](p5_results/cbow-review/cv_metrics.csv)含 19 种方法 × 3 个种子 × 5 个统计范围。每篇送入 P2 的值为当前折分数减去其四折阈值，取 P2 的 `zero` 列以保留原决策。285 行 macro-F1 和混淆矩阵均经 P2 原脚本核对。P2 本人在团队层面的复核仍可独立进行。
- [完整验证集调阈结果](p5_results/cbow-review/A-validation.json)中 A 为 0.9785。[P5 实验登记](p5_results/cbow/experiments.csv)和[学生消融](p5_results/cbow/summary.csv)也在同一验证集上选阈、计分，不能与五折数值直接比较。
- [模型与阈值](p5_results/cbow-models/)中包含三对训练权重、训练记录和 CPU 回放报告。分语言部署阈值取最优分界两侧相邻分数的中点，保留验证分类并避免 CPU/GPU 数值误差翻转边界。三种子共 10,800 次原文回放与 GPU 标签一致。另有 21 个学生模型、75,600 次基于损失对的回放和[文件校验值](p5_results/cbow/manifest.json)。

## P7 按篇接入

先在仓库根目录准备依赖，安装版本见 [requirements-p5.txt](requirements-p5.txt)。本轮使用 Python 3.10.20 和 PyTorch 2.6.0+cu124。下列命令从已获取的 Git 对象提取固定版本，无需切换分支。已有相同版本的目录可直接复用。只读交接时只需要 P3/P4 的 cbow 源码。

```bash
mkdir -p .local/team/p34 .local/team/p2
git archive 246faad968fd2f616b096caf94c08f03bb1558a4 cbow | tar -xf - -C .local/team/p34
git archive b38d70af1851b38e605f5e7f6b427da7d750e108 baselines.py evaluate.py results/split.json | tar -xf - -C .local/team/p2
export PYTHONPATH=.local/team/p34:.local/team/p2
```

```python
from pathlib import Path
from p5.bridge import Handoff

models = Path("p5_results/cbow-models")
scorer = Handoff(Path("p5_results/cbow"), models, models, seed=42)

def score_one(language, text):
    return scorer.one(language, text)
```

单篇输入仅用正文和随篇提供的语言。返回值中 `label` 是分语言 B0 预测，`p_s` 为可选诊断概率，默认 K2-light，绝不自动改判。Arabic 仍返回 B0 标签和空概率。语言未知、文本无有效目标或 OOV ≥5% 时返回 `None`，交还 P7 已有路由。不要把 `None` 当标签 0。此处没有为未知语言补造软标签。P7 的旧 `predict_test.py` 仍加载旧参考权重，请勿混用两个版本。P5 没有修改 P7 分支。

## 复核与复现

先按 README 准备 `.local/p1`，将官方训练集放在 `raw_data/2_train.json`。P2 评测脚本从自身上级目录读取训练文件哈希，故在隔离目录创建本地链接。输出均选新目录。

```bash
test -e .local/team/2_train.json || ln -s ../../raw_data/2_train.json .local/team/2_train.json
python -m unittest discover -s tests -q
python -m p5.verify p5_results/cbow --reference p5_results/cbow-models --out runs/check-cbow
python -m p5.replay --out runs/replay-cbow
python -m p5.review --directory p5_results/cbow --control p5_results/cbow-review \
  --export runs/p2-inputs --out runs/p2-review
```

从头训练时，在上述固定源码环境中执行以下命令。每组训练分数与检查点绑定，重训可能因设备差异产生不同哈希和阈值。不要复用旧阈值。

```bash
python -m p5.align
python -m p5.baseline --out .local/new-A
python -m p5.cbow --devices cuda:0 --out .local/new-B0
python -m p5.run --config configs/cbow-p1.json --scores .local/new-B0 --out runs/new-student
python -m p5.verify runs/new-student --reference .local/new-B0 --out runs/new-thresholds
python -m p5.review --directory runs/new-student --control .local/new-A \
  --export runs/new-p2-inputs --out runs/new-review
```

`p5.align` 只生成 train/val 文件和核对记录，已有 `.local/team/p34/data/processed` 时拒绝覆盖。若环境有三张空闲 GPU，`--devices` 可按种子顺序指定三张设备。本轮没有使用 P1 留出集选阈、模型选择或评估，未读取官方测试文件，未提交 Codabench。
