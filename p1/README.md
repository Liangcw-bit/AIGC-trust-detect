# P1 · 数据划分与复现

本目录基于 p6 的 698361a，独立保留定稿要求的 seed 42 版本。仓库根目录的 data/ 与教师结果仍属于 P6。尚未确定全组统一采用哪个版本。

## 合并前请 P7 和 P6 核对

**请勿直接把 P6 软标签用于 P1 训练。** P6 使用 p6-split-v1-2026，并仅做 NFC 和首尾清理。按 P1 规则重新规范化后，24,000 篇全部一一对应，12,350 篇正文空白有变化，11,094 篇分区不同。

| P6 文件 | 对应 P1 train | 对应 P1 val | 对应 P1 holdout |
|---|---:|---:|---:|
| teacher_soft_labels.csv | 8,910 | 1,860 | 1,830 |
| teacher_val_predictions.csv | 798 | 196 | 206 |

即使只保留训练交集，P6 的验证与门控也已涉及 P1 留出样本，不能据此声称 P1 留出集独立。建议先统一划分与评测协议，再决定教师结果的使用范围。P1 的防泄漏报告只覆盖 P1 内部。

## 文件与命令

- [数据卡和泄漏报告](P1_数据卡与泄漏报告.md) 与 [复现步骤](INTERFACES.md)
- [冻结清单](reports/split.json) 与 [校验值](reports/manifest.json)
- [P6 ID 对照](reports/p6_mapping.csv) 与 [分区差异](reports/p6_overlap.json) 仅供审计，未导出教师分数。ID 前缀含标签，禁止用作模型特征。

从仓库根目录运行以下命令即可离线检查，不需要 API 或下载原始数据。完整重建请在 p1 目录执行 INTERFACES.md 中的命令。

```powershell
cd p1
python -m unittest discover -s tests
python compare_p6.py
```
