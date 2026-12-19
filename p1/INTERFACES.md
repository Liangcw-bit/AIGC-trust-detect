# Task 2 · P1 数据接口 v1

从项目根目录运行，使用 Python 3.12.4 标准库。已生成的 data/frozen 为只读约定，训练代码不得重新划分。正式模型词表由 P3/P4 共同维护。

## 复现

已持有官方训练文件的组员跳过下载。仅限获授权的 Task 2 用途。

```powershell
New-Item -ItemType Directory -Force data
curl.exe -fSL https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/2_train.json -o data/2_train.json
python -m unittest discover -s tests -v
python -m src.data.prepare
python -m src.data.prepare --verify
```

已有冻结目录时直接运行最后一行。生成器检查原始文件 SHA-256 与 4000 × 5 结构，拒绝覆盖已有目录。核验命令在临时目录重建后逐文件比较，包括代码哈希。若源文件版本变更，先由 P1/P7 复核差异。保留源码原始换行，尤其避免 Git 自动转换。

## 读取

```python
from pathlib import Path
import json

with Path("data/frozen/train.jsonl").open(encoding="utf8") as f:
    for line in f:
        sample = json.loads(line)
        text, label = sample["text"], sample["label"]
```

- split.json 是 UTF-8 JSON 数组。每行对象包含 id、label、group、language、split。三份同名分区 JSONL 另含 text 与 source_ids。按 id 关联预测和教师缓存，不依赖文件顺序。
- id 为 H: 或 G: 加规范化正文 UTF-8 的 SHA-256 十六进制摘要。label 为整数 0（人类）或 1（生成）。source_ids 是排序后的官方文本对 ID 数组。本版人类篇对应 5 个来源，生成篇对应 1 个。group 为连通分量内最小 H 类 ID。**id 前缀直接暴露标签，禁止将 id、group、source_ids 或其长度作为特征。**
- language 保留原值 Arabic、Ancient Greek、Classical Chinese、Latin。split 为 train、val、holdout。P3/P4 分别取 train 的 0/1 类，P5 按 group 配对。P2/P7 只用 val 选阈值和配置。holdout 仅在配置锁定后一次评估。P6 的教师调用另受合规门限制。
- reference_vocab.json 是 P1 核验基准，字符映射至整数，<PAD> 为 0、<UNK> 为 1。仅统计 train 非空白字符，频率降序，同频按 Unicode 码点升序，最多 20000 个。unk.json 按篇给出未知字符数、非空白字符数及其比值。P3/P4 若采用其他空白或同频策略，需同步重算 UNK 并记录版本。
- stats.json 按分区、语言（含 overall）、标签汇总，长度以含空格的 Unicode 码点数计。audit.json 为核对结果，conflicts.json 记录移除文本摘要与两类来源，near.json 记录候选对，manifest.json 列出输入、代码、输出校验值。

## 交接范围

P1 只验证数据与参考词表。模型训练时是否使用了 holdout、实际 vocab.json 的来源、阈值拟合记录及最终模型文件仍需各负责人交给 P1/P7 复核。开发用 Flash 只接收编程需求，不参与数据标注或分类。不要上传原始语料、正文分区或本地开发日志。

## 组内压缩包

P1_Task2.zip 不含正文。包内 reports/ 是核验副本，按上方步骤生成 data/frozen 后比对两份 split.json 的 SHA-256，应同为 2a6a8ae3dfdb66c0c74e4a0af20cc1c5e85a89ce02edee046a1719ad76f94324。当前参考词表有 7,804 个普通字符。压缩包仅供已获授权的组员内部使用。
