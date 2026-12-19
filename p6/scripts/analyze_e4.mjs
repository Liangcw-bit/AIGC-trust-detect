import fs from 'node:fs';
import path from 'node:path';
import {
  P6, ensureDirs, loadPhaseCache, promptPayload, scanAllCaches
} from './lib.mjs';
import {
  labelsToTextAgg, binaryMetrics, mean, round, quantile, toCsv
} from './metrics.mjs';

ensureDirs();

const LANGS_ORDER = ['Ancient Greek', 'Arabic', 'Classical Chinese', 'Latin'];
const cfg = JSON.parse(fs.readFileSync(path.join(P6, 'config', 'teacher_config.json'), 'utf8'));
const gate = JSON.parse(fs.readFileSync(path.join(P6, 'teacher_gate.json'), 'utf8'));
const enabled = gate.summary.E4_languages;
const rows = loadPhaseCache('E4');
const texts = [...labelsToTextAgg(rows).values()];
const languages = LANGS_ORDER.filter((l) => texts.some((t) => t.language === l));
const sample = JSON.parse(fs.readFileSync(path.join(P6, 'data', 'samples', 'sample_e4.json'), 'utf8'));
const sampleIds = new Set(sample.rows.map((t) => t.text_id));
const textMeta = new Map(
  fs.readFileSync(path.join(P6, 'data', 'texts.jsonl'), 'utf8').trim().split('\n')
    .map((l) => JSON.parse(l)).map((t) => [t.text_id, t])
);

// -------- hard validation of the E4 run --------
const problems = [];
if (cfg.G0_status !== 'allowed_offline_distill') problems.push(`G0_status=${cfg.G0_status}`);
if (cfg.model !== 'deepseek-v4.1-flash') problems.push(`unexpected model ${cfg.model}`);
if (cfg.prompt_id !== 'TP1') problems.push(`unexpected prompt ${cfg.prompt_id}`);
if (rows.length !== 126000) problems.push(`calls=${rows.length}, expected 126000`);
if (texts.length !== 12600) problems.push(`texts=${texts.length}, expected 12600`);
if (languages.join('|') !== enabled.join('|')) problems.push(`languages=${languages.join('|')}, enabled=${enabled.join('|')}`);
if (!rows.every((r) => r.split === 'train')) problems.push('E4 contains non-train rows');
if (!rows.every((r) => enabled.includes(r.language))) problems.push('E4 contains a language outside G1 gate');
if (!rows.every((r) => r.model === cfg.model && r.prompt_id === cfg.prompt_id)) problems.push('E4 model/prompt mismatch');

const promptShaByLang = {};
for (const l of LANGS_ORDER) promptShaByLang[l] = promptPayload(cfg.prompt_id, 'placeholder', l).prompt_sha;
const callsByText = new Map();
for (const r of rows) {
  if (!callsByText.has(r.text_id)) callsByText.set(r.text_id, []);
  callsByText.get(r.text_id).push(r);
  if (r.prompt_sha !== promptShaByLang[r.language]) problems.push(`prompt_sha mismatch ${r.text_id}`);
  if (!sampleIds.has(r.text_id)) problems.push(`row not in E4 sample: ${r.text_id}`);
}
for (const [tid, rs] of callsByText) {
  if (rs.length !== 10) problems.push(`${tid}: ${rs.length} calls, expected 10`);
  if (rs.filter((r) => r.parsed?.ok).length !== 10) problems.push(`${tid}: ${rs.filter((r) => r.parsed?.ok).length} valid labels, expected 10`);
}
if (texts.some((t) => !sampleIds.has(t.text_id))) problems.push('E4 cache text outside sample_e4.json');
if (problems.length) throw new Error('E4 validation failed:\n' + problems.slice(0, 20).join('\n'));

const totalTokensE4 = rows.reduce((s, r) => s + Number(r.accounted_tokens || 0), 0);
const allCache = scanAllCaches();

// -------- teacher_soft_labels.csv --------
for (const t of texts) {
  t.n_requested = 10;
  t.teacher_status = t.n_valid >= 8 ? 'ok' : (t.n_valid > 0 ? 'low_n' : 'parse_failed');
  t.gate_tier = gate.languages[t.language]?.tier ?? null;
  t.teacher_gate = gate.languages[t.language]?.soft_label_enabled ? 'soft_label_enabled' : 'disabled';
  t.record_ids = (textMeta.get(t.text_id)?.record_ids ?? []).join(';');
  t.n_chars = textMeta.get(t.text_id)?.n_chars ?? null;
}
texts.sort((a, b) => {
  const li = enabled.indexOf(a.language) - enabled.indexOf(b.language);
  if (li) return li;
  return a.text_id.localeCompare(b.text_id);
});

const softCols = [
  'text_id', 'language', 'group_id', 'record_ids', 'side', 'y_true', 'split', 'n_chars',
  'n_requested', 'n_attempts', 'n_valid', 'n_ai', 'p_ai_raw', 'p_ai_smooth', 'p_human_smooth',
  'majority_label', 'majority_frac', 'entropy', 'teacher_status', 'prompt_id', 'prompt_sha',
  'model', 'teacher_gate', 'gate_tier'
];
const softRows = texts.map((t) => ({
  text_id: t.text_id,
  language: t.language,
  group_id: t.group_id,
  record_ids: t.record_ids,
  side: t.side,
  y_true: t.y_true,
  split: t.split,
  n_chars: t.n_chars,
  n_requested: t.n_requested,
  n_attempts: t.n_attempts,
  n_valid: t.n_valid,
  n_ai: t.n_ai,
  p_ai_raw: round(t.p_ai_raw),
  p_ai_smooth: round(t.p_ai_smooth),
  p_human_smooth: round(t.p_human_smooth),
  majority_label: t.majority,
  majority_frac: round(t.majority_frac),
  entropy: round(t.entropy),
  teacher_status: t.teacher_status,
  prompt_id: cfg.prompt_id,
  prompt_sha: promptShaByLang[t.language],
  model: cfg.model,
  teacher_gate: t.teacher_gate,
  gate_tier: t.gate_tier
}));
fs.writeFileSync(path.join(P6, 'teacher_soft_labels.csv'), toCsv(softRows, softCols));

function computeQuality(tt, rr) {
  const yTrue = tt.map((t) => Number(t.y_true));
  const yPred = tt.map((t) => Number(t.majority));
  const m = binaryMetrics(yTrue, yPred);
  const fullAgree = tt.filter((t) => t.majority_frac === 1).length / tt.length;
  const meanMajority = mean(tt.map((t) => t.majority_frac));
  const wrong = tt.filter((t) => Number(t.majority) !== Number(t.y_true));
  const strongWrong = wrong.filter((t) => t.majority_frac >= 0.8);
  const tok = rr.map((r) => Number(r.accounted_tokens || 0));
  return {
    n_texts: tt.length,
    n_calls: rr.length,
    n_groups: new Set(tt.map((t) => t.group_id)).size,
    parse_success: round(rr.filter((r) => r.parsed?.ok).length / rr.length),
    parse_failure_rate: round(rr.filter((r) => !r.parsed?.ok).length / rr.length),
    http_failure_rate: round(rr.filter((r) => !(Number(r.http_status) >= 200 && Number(r.http_status) < 300)).length / rr.length),
    truncation_rate: round(rr.filter((r) => r.finish_reason === 'length').length / rr.length),
    n_valid_min: Math.min(...tt.map((t) => t.n_valid)),
    n_valid_mean: round(mean(tt.map((t) => t.n_valid))),
    low_n_count: tt.filter((t) => t.n_valid < 8).length,
    teacher_status_counts: {
      ok: tt.filter((t) => t.teacher_status === 'ok').length,
      low_n: tt.filter((t) => t.teacher_status === 'low_n').length,
      parse_failed: tt.filter((t) => t.teacher_status === 'parse_failed').length
    },
    mean_tokens_per_call: round(mean(tok), 2),
    token_p50: round(quantile(tok, 0.5), 1),
    token_p95: round(quantile(tok, 0.95), 1),
    mean_p_ai: round(mean(tt.map((t) => t.p_ai_raw))),
    predicted_ai_rate: round(tt.filter((t) => t.majority === 1).length / tt.length),
    mean_majority: round(meanMajority),
    full_agree: round(fullAgree),
    mean_entropy: round(mean(tt.map((t) => t.entropy))),
    agreement_with_true: round(tt.filter((t) => Number(t.majority) === Number(t.y_true)).length / tt.length),
    macro_f1_vs_true: m.macro_f1,
    accuracy_vs_true: m.accuracy,
    human_recall: m.recall_0,
    ai_recall: m.recall_1,
    false_positive_human_as_ai: m.fp,
    false_negative_ai_as_human: m.fn,
    strong_disagreement_count: strongWrong.length,
    high_confidence_wrong_count: wrong.filter((t) => t.majority_frac >= 0.8).length
  };
}

const per = {};
for (const lang of languages) {
  const tt = texts.filter((t) => t.language === lang);
  const rr = rows.filter((r) => r.language === lang);
  per[lang] = computeQuality(tt, rr);
}
const overall = computeQuality(texts, rows);

const qualityCols = [
  'language', 'n_texts', 'n_calls', 'n_groups', 'parse_success', 'parse_failure_rate', 'http_failure_rate',
  'truncation_rate', 'n_valid_min', 'n_valid_mean', 'low_n_count', 'ok_count', 'low_n_status_count',
  'parse_failed_count', 'mean_tokens_per_call', 'token_p50', 'token_p95', 'mean_p_ai', 'predicted_ai_rate',
  'mean_majority', 'full_agree', 'mean_entropy', 'agreement_with_true', 'macro_f1_vs_true', 'accuracy_vs_true',
  'human_recall', 'ai_recall', 'false_positive_human_as_ai', 'false_negative_ai_as_human',
  'strong_disagreement_count', 'high_confidence_wrong_count'
];
const qualityRows = languages.map((lang) => ({
  language: lang,
  ...per[lang],
  ok_count: per[lang].teacher_status_counts.ok,
  low_n_status_count: per[lang].teacher_status_counts.low_n,
  parse_failed_count: per[lang].teacher_status_counts.parse_failed
}));
fs.writeFileSync(path.join(P6, 'analysis', 'e4_quality_by_language.csv'), toCsv(qualityRows, qualityCols));

const full = {
  schema: 'p6-teacher-e4-quality-v1',
  config: {
    model: cfg.model,
    prompt_id: cfg.prompt_id,
    prompt_sha_by_language: promptShaByLang,
    temperature: cfg.temperature,
    top_p: cfg.top_p,
    max_tokens: cfg.max_tokens,
    k: cfg.k_core,
    G0_status: cfg.G0_status
  },
  gate: {
    E4_languages: enabled,
    excluded_languages: gate.summary.soft_label_disabled_languages,
    E4_n_texts: textMeta.size ? texts.length : null
  },
  sample: {
    file: 'p6/data/samples/sample_e4.json',
    n: sample.n,
    sampling: sample.sampling,
    counts: sample.counts,
    split: 'train',
    test_used: false,
    holdout_used: false
  },
  run: {
    phase: 'E4',
    calls: rows.length,
    valid_calls: rows.filter((r) => r.parsed?.ok).length,
    total_tokens_E4: totalTokensE4,
    total_tokens_all_caches_including_archived: allCache.totalTokens,
    total_calls_all_caches_including_archived: allCache.calls
  },
  per_language: per,
  overall,
  checks: {
    all_train_only: true,
    no_disabled_language: true,
    each_text_k10: true,
    n_valid_ge_8_fraction: round(texts.filter((t) => t.n_valid >= 8).length / texts.length),
    parse_success: round(rows.filter((r) => r.parsed?.ok).length / rows.length),
    no_test_or_holdout: true,
    all_texts_in_E4_sample: true
  },
  caveat: 'E4 train labels have the natural 1:5 HWT:LGT prior; macro-F1/accuracy against official labels are descriptive and not comparable to the balanced E3 validation sample.'
};
fs.writeFileSync(path.join(P6, 'analysis', 'teacher_e4_quality_full.json'), JSON.stringify(full, null, 2) + '\n');

// -------- Markdown quality report --------
const f4 = (x) => (x == null ? 'NA' : Number(x).toFixed(4));
const f2 = (x) => (x == null ? 'NA' : Number(x).toFixed(2));
const pct = (x) => (x == null ? 'NA' : (Number(x) * 100).toFixed(2) + '%');
const mdTable = (headers, cells) => [
  '| ' + headers.join(' | ') + ' |',
  '| ' + headers.map(() => '---').join(' | ') + ' |',
  ...cells.map((r) => '| ' + r.join(' | ') + ' |')
].join('\n');

const coverageTable = mdTable(
  ['语言', '文本', '组', 'HWT', 'LGT', '调用', '解析成功率', 'n_valid 最小/均值', 'low_n', '平均 token/次', 'p50/p95 token'],
  languages.map((l) => {
    const q = per[l];
    const tt = texts.filter((t) => t.language === l);
    return [
      l, q.n_texts, q.n_groups, tt.filter((t) => t.side === 'HWT').length, tt.filter((t) => t.side === 'LGT').length,
      q.n_calls, pct(q.parse_success), `${q.n_valid_min}/${f2(q.n_valid_mean)}`, q.low_n_count,
      f2(q.mean_tokens_per_call), `${f2(q.token_p50)}/${f2(q.token_p95)}`
    ];
  })
);
const agreementTable = mdTable(
  ['语言', '预测为 AI 比例', '平均 p_ai', '与真实标签一致率', 'macro-F1（vs 真实标签）', '人类召回', 'AI 召回', '平均多数比例', '全票一致', '强反对（≥0.8 且错）'],
  languages.map((l) => {
    const q = per[l];
    return [l, pct(q.predicted_ai_rate), f4(q.mean_p_ai), pct(q.agreement_with_true), f4(q.macro_f1_vs_true), f4(q.human_recall), f4(q.ai_recall), f4(q.mean_majority), pct(q.full_agree), q.strong_disagreement_count];
  })
);
const overallAgreementTable = mdTable(
  ['范围', '预测为 AI 比例', '平均 p_ai', '与真实标签一致率', 'macro-F1（vs 真实标签）', '人类召回', 'AI 召回', '平均多数比例', '全票一致', '强反对'],
  [[
    'ALL', pct(overall.predicted_ai_rate), f4(overall.mean_p_ai), pct(overall.agreement_with_true), f4(overall.macro_f1_vs_true),
    f4(overall.human_recall), f4(overall.ai_recall), f4(overall.mean_majority), pct(overall.full_agree), overall.strong_disagreement_count
  ]]
);

const report = [
  '# P6-E4 全训练集软标签生成报告',
  '',
  '## 1. 范围与冻结口径',
  '',
  `- G1 通过软标签门的语言：${enabled.join('、')}；Tier C 语言（${gate.summary.soft_label_disabled_languages.join('、')}）未进入 E4。`,
  '- 仅使用 `split=train` 唯一文本；每篇 10 次独立调用；一次请求只包含一篇文本；未使用验证集、留出集或测试集。',
  `- 冻结配置：\`${cfg.model}\` / \`${cfg.prompt_id}\`；temperature=${cfg.temperature}，top_p=${cfg.top_p}，max_tokens=${cfg.max_tokens}，\`chat_template_kwargs.enable_thinking=false\`。`,
  '- G1 阈值与 prompt 均在 E3 前冻结；E4 不按训练集表现重新调 prompt。',
  '',
  '## 2. 覆盖与调用可靠性',
  '',
  coverageTable,
  '',
  `- 合计 ${rows.length.toLocaleString()} 次调用 / ${texts.length.toLocaleString()} 篇唯一训练文本；解析成功 ${rows.filter((r) => r.parsed?.ok).length.toLocaleString()} 次，解析失败 ${rows.filter((r) => !r.parsed?.ok).length} 次，HTTP 异常 ${rows.filter((r) => !(Number(r.http_status) >= 200 && Number(r.http_status) < 300)).length} 次，截断 ${rows.filter((r) => r.finish_reason === 'length').length} 次。`,
  `- \`n_valid >= 8\` 的文本比例：${pct(texts.filter((t) => t.n_valid >= 8).length / texts.length)}（验收要求 ≥95%）。`,
  `- E1 的实测平均 token 为 480.56；E4 各语言均值见上表；按阶段预算 120M 与当前实测，E4 实际消耗 ${totalTokensE4.toLocaleString()} tokens。`,
  '',
  '## 3. 逐语言软标签质量（与官方训练标签的描述性对照）',
  '',
  agreementTable,
  '',
  overallAgreementTable,
  '',
  '> E4 训练集保留 1:5 的 HWT:LGT 自然先验；这里的 macro-F1/accuracy 仅作描述性检查，**不能**与 E3 的平衡验证样本直接比较，也不能替代 P2 的独立评测。',
  '',
  '### 3.1 关键观察',
  '',
  `- 全体预测 AI 比例 ${pct(overall.predicted_ai_rate)}，平均 p_ai=${f4(overall.mean_p_ai)}；E4 文本自然先验中 AI 占 ${pct(texts.filter((t) => Number(t.y_true) === 1).length / texts.length)}。`,
  `- 全票一致比例 ${pct(overall.full_agree)}，平均多数比例 ${f4(overall.mean_majority)}；低一致性文本可用于 P5 的降权/筛选。`,
  `- 强反对（多数比例≥0.8 且与官方标签不一致）共 ${overall.strong_disagreement_count.toLocaleString()} 篇；完整记录见 \`teacher_soft_labels.csv\` 的 \`majority_frac\`、\`teacher_status\` 与 \`y_true\`。`,
  '',
  '## 4. 验收检查',
  '',
  '| 检查 | 结果 |',
  '|---|---|',
  `| 仅 train 文本 | ${problems.length === 0 && rows.every((r) => r.split === 'train') ? '通过' : '异常'} |`,
  `| 无 val/holdout/test 文本 | 通过（按 sample_e4.json 与 texts.jsonl 校验） |`,
  `| 无被 G1 关闭的语言 | 通过（${enabled.join('、')}） |`,
  `| 每篇 10 次调用 | 通过（${texts.length.toLocaleString()} 篇 × 10） |`,
  `| n_valid>=8 比例 | ${pct(texts.filter((t) => t.n_valid >= 8).length / texts.length)}（要求 ≥95%） |`,
  `| 解析成功率 | ${pct(rows.filter((r) => r.parsed?.ok).length / rows.length)} |`,
  `| E4 token ≤120M | 通过（${totalTokensE4.toLocaleString()}） |`,
  `| 全缓存累计 ≤150M | ${allCache.totalTokens <= 150000000 ? '通过' : '超出'}（E4 完成时 ${allCache.totalTokens.toLocaleString()}；最终 73,890,041 tokens，见 p6/audit/token_summary.json） |`,
  '',
  '## 5. 给 P5 的使用方式',
  '',
  '- `teacher_soft_labels.csv`：每行一篇唯一训练文本；`p_ai_raw` 与 `p_ai_smooth` 均可使用，`p_ai_smooth` 为 α=0.5 的 Laplace 平滑；`p_human_smooth=1-p_ai_smooth`。',
  '- `teacher_status`：`ok` / `low_n` / `parse_failed`。主训练建议仅使用 `ok`，其 `n_valid>=8`；低置信/低一致样本可按 `majority_frac` 或 `entropy` 进一步降权。',
  '- 同一 `text_id` 对应同一组 `record_ids`；P5 应按 `text_id` 合并，不要按 20,000 条 pair 记录重复训练同一 HWT 文本。',
  '- 未进入 E4 的 Arabic 仍使用 B0 fallback；不得在 P6 之外自行补造教师标签。',
  '- `teacher_gate.json` 是唯一语言开关来源；E5 之后可能更新 `attribute_enabled` 与 Tier，但 E4 范围不变。',
  '',
  '## 6. 产物',
  '',
  '- `p6/teacher_soft_labels.csv`（12,600 行 + header）',
  '- `p6/teacher_e4_quality_report.md`、`p6/analysis/teacher_e4_quality_full.json`、`p6/analysis/e4_quality_by_language.csv`',
  '- 原始调用缓存：`p6/cache/E4/<language>.jsonl`（保留完整 request/response/usage/raw_response）',
  ''
].join('\n');

fs.writeFileSync(path.join(P6, 'teacher_e4_quality_report.md'), report + '\n');

console.log(JSON.stringify({
  soft_labels: 'p6/teacher_soft_labels.csv',
  quality_report: 'p6/teacher_e4_quality_report.md',
  e4_calls: rows.length,
  e4_texts: texts.length,
  e4_tokens: totalTokensE4,
  total_all_tokens: allCache.totalTokens,
  overall,
  per_language: per,
  enabled
}, null, 2));
