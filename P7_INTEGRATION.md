# P7 合版说明（分支 p7）

基座是默认分支 `p6`（教师交付在仓库根目录）；其他人的交付按**原文件不改**的方式放进子目录：

| 目录 | 来源分支 | 内容 |
|---|---|---|
| 根目录 | p6 | 教师信号、`teacher_gate.json`、`data/texts.jsonl`、审计与 `HANDOFF_*` |
| `p1/` | p1（fast-forward 合入） | `p1/reports/split.json`、`holdout_eligible.json`、`reference_vocab.json`、`p1/INTERFACES.md` |
| `p5/`、`p5_results/`、`configs/p5.json`、`tests/`、`requirements-p5.txt` | P5 | KD-L 学生包与三种子验证结果 |
| `p2/` | p2 | 基线 A / B 代码、模型与验证结果 |

## 已验证
- `python3 -m p5.verify p5_results/reference --out <dir>` 在合版树里跑通：三种子 × 3600 行逐篇回放、阈值与 ZIP 校验一致。
- 融合效果（源自 P5 `fusion_cv.csv`，三种子 5 折分组 CV，整体 macro-F1）：
  B0 分语言阈值 **0.9093** > K1 融合 0.9084 > K2-light 0.9068 > K2 0.9056。
  学生模型未通过 G2，建议保留 B0（P5 README 同结论）。
  分语言 K1 − B0-lang：Ancient Greek +0.0011（种子间不稳）、Classical Chinese +0.0025、Latin −0.0070、Arabic 0（未启用教师）。

## 待补
- `P3` / `P4` 尚无分支：正式 B0 分数与权重没有上传，上面数字都基于 P5 的本地参考 TwinCharLM（`p5-ref-v1`）。
- 官方测试集 `2_test.json`（7031 条）含 **Sanskrit 1943 条（27.6%）**，但训练集 4 语言里没有 Sanskrit，`p1/reports/reference_vocab.json` 也没有天城文字符。P5 学生只支持三个启用语言，且其输入是 B0 的 `L_H/L_G`；「梵文走蒸馏学生」目前无法执行，需另行决定（文本级模型 / 回退常量）。
