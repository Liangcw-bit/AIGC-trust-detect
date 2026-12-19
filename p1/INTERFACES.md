# 数据接口与复现

以下命令在仓库的 p1 目录运行，使用 Python 3.12 标准库。仓库根目录的 data/split.json 是 P6 汇总，p1/reports/split.json 是逐篇清单。两者均保持原有用途。

| P1 清单 | P6 texts.jsonl | 含义 |
|---|---|---|
| id | text_id | 规范化正文 UTF-8 的 SHA-256，无类别前缀 |
| group | group_id | 原文的 text_id |
| label | y_true | 0 人类、1 生成 |
| language | language | Arabic、Ancient Greek、Classical Chinese、Latin |
| split | split | train、val、holdout |

正文使用 text，来源使用 record_ids。仅用 ID 关联，不能将 ID、组 ID、两者是否相等、来源数量、side 等元数据用作分类特征。教师验证表只覆盖验证集中的 1,200 篇。

## 读取

```python
import json
from pathlib import Path

def read_part(part):
    if part not in {"train", "val", "holdout"}:
        raise ValueError(part)
    eligible = set(json.loads(Path("reports/holdout_eligible.json").read_bytes()))
    with open("../data/texts.jsonl", encoding="utf8") as f:
        for t in map(json.loads, f):
            if t["split"] == part and (part != "holdout" or t["text_id"] in eligible):
                yield t
```

示例按建议排除标记组。只在配置冻结后使用 holdout。训练用 train，阈值和模型选择用 val。

## 核验

在本地准备官方训练文件 [2_train.json](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/2_train.json)，默认位置为仓库根目录 raw_data/2_train.json。也可通过 --raw 指定其他位置。请勿提交原始数据。

```powershell
python -m unittest discover -s tests -v
python -m src.data.prepare --verify
New-Item -ItemType Directory -Force data
python -m src.data.prepare --out data/rebuilt
```

最后一行是可选的独立重建。现有目录不会被覆盖。--verify 在临时目录重算并逐文件核对 SHA-256。--p6 可指定 P6 仓库根目录。若原始数据出现跨组重复、同文异标签、教师表错位或异常跨分区近重复，程序中止并要求复查，不自动重排。所有核验均离线执行。
