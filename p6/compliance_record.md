# P6 G0 合规记录

## 状态

- `G0_status`: **allowed_offline_distill**
- 依据：用户向 Task 2 主办方咨询后转述的官方书面答复（原文已保存在下方）
- 凭证状态：工作区当前只有用户转述原文，**原始邮件 `.eml`/聊天截图附件未附**；如审核要求原始凭证，需由用户补充，本记录不臆造时间与附件。
- 允许范围（按答复）：
  - 对本地小模型做知识蒸馏与监督微调，包括使用**软标签**；
  - 使用**风格属性等辅助软标签**；
  - 使用**公开预训练嵌入模型**；
  - 使用 API LLM 做**直接或辅助的 AI 检测**；
  - 前提：所有 **prompt、response、CoT 记录与中间日志/文件**必须严格保留；
  - 若审核发现任何外部数据，成绩可能直接作废；使用前必须自查公平性。

## 官方答复原文（用户转述）

> (1) It is feasible to apply knowledge distillation to the supervised fine-tuning of small LLMs, including providing soft labels such as style attributes. Pretrained embedding models can also be adopted for this purpose.
>
> (2) Using API-LLMs for direct or auxiliary AI detection is permitted under the rules, but all logs, including CoT records and prompts, must be strictly retained. In addition, if any external data is identified during our review, your results may be directly invalidated. I request that you perform checks prior to use, as this is necessary to uphold the fairness of the competition.

## 本阶段执行口径

1. 仅使用官方 `2_train.json`；不下载、不引入外部语料、不使用 RAG、不联网检索、不要求教师核对原文来源。
2. 所有教师调用保留完整 system/user prompt、完整 response、原始响应 JSON、usage、模型版本、时间、用途，逐行追加写入 `p6/cache/E*/<language>.jsonl`（10 个缓存目录、32 个分片）；审计用合并副本 `p6/audit/teacher_cache.jsonl` 由分片按字节原样拼接（147,207 行 / 617,692,785 bytes），不删行、不改字段。
3. 若模型返回 `reasoning_content` / CoT，原样保留；不主动要求解释。
4. 教师只做分类/软标签与属性评分，不生成新文本，不做仿写/扩写。
5. 不使用测试集，不看测试集统计，不做测试集阈值/权重选择。
6. 公开预训练嵌入/检查点可用，但 P6 不下载或引入任何外部语料；该条供 P5/P7 使用。
7. 若后续审核要求原始沟通凭证，由用户补充邮件/聊天截图；本记录保留答复原文，不臆造时间与附件。

## 预算与审计

- 总硬上限：**150,000,000 tokens**。
- 每阶段、每次调用计费；`p6/audit/token_ledger.csv` 与 `p6/audit/token_summary.json` 为准。
- 不删除任何中间缓存；失败调用同样保留。
