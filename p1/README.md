# P1 数据交接 · P6 兼容版

本版沿用 P6 提交 698361a 的种子、规范化、文本 ID 和分区。旧版 seed 42 划分、带 H/G 前缀的 ID 及旧词表已停用。请从仓库根目录的 data/texts.jsonl 读取正文，按 text_id 关联现有教师表。无需重跑 API。

| 用途 | 文件 | 数量 |
|---|---|---:|
| 全量划分 | [split.json](reports/split.json) | 24,000 篇 |
| 单独标记的拉丁语留出组 | [holdout_flags.json](reports/holdout_flags.json) | 6 篇 |
| 建议最终评测名单 | [holdout_eligible.json](reports/holdout_eligible.json) | 3,594 篇 |

**P2/P7 请在首次评测前固定评测范围。** 完整 holdout 仍为 3,600 篇，建议剔除标记组后评测，避免训练集近重复影响结果。不要根据两版分数选择名单。P5 保留全部 12,600 条训练软标签。

- [数据卡与泄漏报告](P1_数据卡与泄漏报告.md)
- [字段、读取示例与复现命令](INTERFACES.md)
- [核验统计](reports/audit.json) · [文件校验值](reports/manifest.json)
