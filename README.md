# 多语言古文生成检测 · Character CBOW 与 Structure CBOW

面向 [AIGCTrustDetect Task 2](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track2)，判断一篇古文由人撰写（HWT，0）还是由大语言模型生成（LGT，1）。

## 两种文本表示

每种方法分别在人类文本和生成文本上训练一套 CBOW。对每个目标位置，分别平均池化左右各 5 个位置的嵌入，拼接后预测中心位置。两套模型的篇均交叉熵之差为 $s(x)=L_H(x)-L_G(x)$。当 $s(x)>\tau$ 时判为 LGT，阈值在内部验证集上按 Macro-F1 选择。

| 方法 | 64 维输入 | 预测目标 |
| --- | --- | --- |
| Character CBOW | 从训练词表查得的字符嵌入 | 中心字符，输入与输出共享嵌入表 |
| Structure CBOW | Unicode 类别 16 维、篇内频率排名 16 维、统计特征 32 维 | 类别与排名的组合，共 1,980 类 |

Character 将未知字符映射为 `<UNK>`，跳过未知字符和空格的目标损失。Structure 把正文分成两半，预测一半时用另一半统计频率、首次出现位置、左右邻字符熵、出现间隔均值和方差，避免目标位置影响统计表。排名保留前 64 名，其余分为低频和未出现两类。

## 内部实验

按原文及其生成版本分组划分，训练、验证、内部测试分别为 16,800、3,600、3,600 篇。语言留一（LOLO）每次用三种语言训练和校准，在第四种语言上评估。下表均为 Macro-F1。

| 方法 | 内部测试 | 留出古汉语 | 留出阿拉伯语 | 留出古希腊语 | 留出拉丁语 | LOLO 均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Character | 0.8952 | 0.6366 | 0.1887 | 0.1429 | 0.1429 | 0.2778 |
| Structure | 0.7545 | 0.4566 | 0.4190 | 0.1429 | 0.7628 | 0.4453 |

Character 在四种已知语言上表现更好。Structure 的跨语言平均分较高，主要增益来自拉丁语。

## 三级门控与预测

按单篇正文中词表外字符占非空白字符的比例（OOV 率）选择模型。低于 5% 时使用 Character，达到 50% 时使用 Structure，中间区间等权融合。融合前，各自的分数先减去分类阈值，再除以验证集绝对边距中位数。

在人工隐藏字符类型的验证实验中，三级门控的平均 Macro-F1 为 0.7924，Character 为 0.6941，Structure 为 0.7594。该实验衡量字符缺失鲁棒性，真实跨语言表现见上表。

### 三级门控的内部测试结果

| 语言 | 篇数 | Macro-F1 | Accuracy | 最高 OOV 率 | Character 触发率 | Structure 触发率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 古汉语 | 900 | 0.9555 | 97.56% | 2.95% | 100% | 0% |
| 阿拉伯语 | 900 | 0.7682 | 85.44% | 0.85% | 100% | 0% |
| 古希腊语 | 900 | 0.9083 | 95.22% | 0.29% | 100% | 0% |
| 拉丁语 | 900 | 0.9661 | 98.11% | 0.11% | 100% | 0% |
| **总体** | **3600** | **0.8952** | **94.08%** | **2.95%** | **100%** | **0%** |

触发率按参与判别的篇数计算，融合时两个模型各计一次。全部文档的 OOV 率均低于 5%，因此仅调用 Character，融合与单独调用 Structure 均为 0 篇。该结果无法衡量高 OOV 时的融合收益。运行 `python -m cbow.evaluation.local_gate` 可复核，结果保存在 `runs/local_gate_metrics.json`。

### 本地运行

原实验环境为 Python 3.7.13、PyTorch 1.12.1（CUDA 11.6）和 NumPy 1.21.6。在项目根目录执行命令。数据和权重需另行准备。

#### 从头训练

将官方训练文件放在 `data/raw/2_train.json`。在没有旧输出的目录下依次执行，按组划分训练集、验证集和内部测试集（70:15:15）。两套模型都只用验证集校准。

~~~bash
python -m cbow.check_gpu
python -m cbow.data.prepare
python -m cbow.data.dataset --check
python -m cbow.training.character
python -m cbow.training.calibrate
python -m cbow.training.structure run full
python -m cbow.training.scales
python -m cbow.evaluation.local_gate
~~~

Character 权重和阈值位于 `runs/default42/`，Structure 使用 `runs/structure_v1/full/best.pt`。`runs/gate_scales.json` 保存配套的融合尺度。更换权重时需重新校准，复用原模型时请保留原尺度。

#### 复核与诊断

已有数据和模型时，可直接检查划分、校准结果及内部测试指标。后两条命令用于验证集一致性分析和人工 OOV 扰动实验。

~~~bash
python -m cbow.data.prepare --check
python -m cbow.training.calibrate --check
python -m cbow.evaluation.local_gate
python -m cbow.evaluation.agreement
python -m cbow.evaluation.oov_stress
~~~

#### 四折留一语言实验（可选）

~~~bash
python -m cbow.data.leave_one_out
for fold in F1 F2 F3 F4; do python -m cbow.training.character_fold "$fold" || break; done
python -m cbow.evaluation.character_lolo
python -m cbow.training.structure run lolo
~~~

#### 逐篇预测

将官方测试文件放在 `data/test/2_test.json`，运行 `python -m cbow.predict`。输出为 `runs/three_gate_test/prediction.json`，已有文件不会被覆盖。
