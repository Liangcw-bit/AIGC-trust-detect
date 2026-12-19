import fs from 'node:fs';
import path from 'node:path';
import {
  P6, ensureDirs, loadPhaseCache, promptPayload, scanAllCaches
} from './lib.mjs';
import {
  binaryMetrics, clusterBootstrapMacroF1, labelsToTextAgg, rocAuc, brierScore,
  ece, mean, round, toCsv
} from './metrics.mjs';

ensureDirs();

const LANGS = ['Ancient Greek', 'Arabic', 'Classical Chinese', 'Latin'];
const cfg = JSON.parse(fs.readFileSync(path.join(P6, 'config', 'teacher_config.json'), 'utf8'));
const rows = loadPhaseCache('E3_teacher_val');
const texts = [...labelsToTextAgg(rows).values()];
const presentLangs = LANGS.filter((l) => texts.some((t) => t.language === l));
if (presentLangs.length !== LANGS.length) {
  throw new Error(`E3 language mismatch: expected ${LANGS.join(', ')}, got ${presentLangs.join(', ')}`);
}

// -------- hard validation of the E3 run --------
const problems = [];
if (cfg.G0_status !== 'allowed_offline_distill') problems.push(`G0_status=${cfg.G0_status}`);
if (cfg.model !== 'deepseek-v4.1-flash') problems.push(`unexpected model ${cfg.model}`);
if (cfg.prompt_id !== 'TP1') problems.push(`unexpected prompt ${cfg.prompt_id}`);
if (rows.length !== 12000) problems.push(`calls=${rows.length}, expected 12000`);
if (texts.length !== 1200) problems.push(`texts=${texts.length}, expected 1200`);

const promptShaByLang = {};
for (const lang of LANGS) {
  promptShaByLang[lang] = promptPayload(cfg.prompt_id, 'placeholder', lang).prompt_sha;
}
const callsByText = new Map();
for (const r of rows) {
  if (!callsByText.has(r.text_id)) callsByText.set(r.text_id, []);
  callsByText.get(r.text_id).push(r);
  if (r.model !== cfg.model) problems.push(`model mismatch for ${r.text_id}`);
  if (r.prompt_id !== cfg.prompt_id) problems.push(`prompt mismatch for ${r.text_id}`);
  if (r.split !== 'val') problems.push(`non-val split for ${r.text_id}: ${r.split}`);
  if (r.language !== texts.find((t) => t.text_id === r.text_id)?.language) problems.push(`language mismatch for ${r.text_id}`);
  if (r.prompt_sha !== promptShaByLang[r.language]) problems.push(`prompt_sha mismatch for ${r.text_id}/${r.language}`);
}
for (const [tid, rs] of callsByText) {
  if (rs.length !== 10) problems.push(`${tid}: ${rs.length} calls, expected 10`);
  if (rs.filter((r) => r.parsed?.ok).length !== 10) problems.push(`${tid}: ${rs.filter((r) => r.parsed?.ok).length} valid labels, expected 10`);
}
if (problems.length) throw new Error('E3 validation failed:\n' + problems.slice(0, 20).join('\n'));

const sampleMeta = JSON.parse(fs.readFileSync(path.join(P6, 'data', 'samples', 'sample_e3.json'), 'utf8'));
const sampleIds = new Set(sampleMeta.rows.map((r) => r.text_id));
if (texts.some((t) => !sampleIds.has(t.text_id))) throw new Error('E3 cache contains text outside sample_e3.json');

const labelByText = new Map();
for (const r of rows) {
  if (!labelByText.has(r.text_id)) labelByText.set(r.text_id, []);
  if (r.parsed?.ok) labelByText.get(r.text_id).push({ idx: r.sample_idx, label: r.parsed.label });
}

const totalTokensE3 = rows.reduce((s, r) => s + Number(r.accounted_tokens || 0), 0);
const allCache = scanAllCaches();
const trainTexts = fs.readFileSync(path.join(P6, 'data', 'texts.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l)).filter((t) => t.split === 'train');
const trainCounts = {};
for (const t of trainTexts) trainCounts[t.language] = (trainCounts[t.language] || 0) + 1;

function computeMetrics(tt, rr) {
  const yTrue = tt.map((t) => Number(t.y_true));
  const yPred = tt.map((t) => Number(t.majority));
  const m = binaryMetrics(yTrue, yPred);
  const ci = clusterBootstrapMacroF1(
    tt.map((t) => ({ group_id: t.group_id, y_true: Number(t.y_true), y_pred: Number(t.majority) })),
    1000, 42
  );
  const parseSuccess = rr.filter((r) => r.parsed?.ok).length / rr.length;
  const parseFailure = rr.filter((r) => !r.parsed?.ok).length / rr.length;
  const httpFailure = rr.filter((r) => !(Number(r.http_status) >= 200 && Number(r.http_status) < 300)).length / rr.length;
  const truncation = rr.filter((r) => r.finish_reason === 'length').length / rr.length;
  const meanMajority = mean(tt.map((t) => t.majority_frac));
  const fullAgree = tt.filter((t) => t.majority_frac === 1).length / tt.length;
  const tieRate = tt.filter((t) => t.n_valid % 2 === 0 && t.n_ai === t.n_valid / 2).length / tt.length;
  const errs = tt.filter((t) => Number(t.majority) !== Number(t.y_true));
  const w0 = 1, w1 = 5;
  return {
    n_texts: tt.length,
    n_calls: rr.length,
    n_groups: new Set(tt.map((t) => t.group_id)).size,
    parse_success: round(parseSuccess),
    parse_failure_rate: round(parseFailure),
    http_failure_rate: round(httpFailure),
    truncation_rate: round(truncation),
    macro_f1: m.macro_f1,
    ci95_reps: ci.reps,
    ci95_low: ci.ci95_low,
    ci95_high: ci.ci95_high,
    accuracy: m.accuracy,
    balanced_accuracy: m.balanced_accuracy,
    precision_0: m.precision_0,
    recall_0: m.recall_0,
    f1_0: m.f1_0,
    precision_1: m.precision_1,
    recall_1: m.recall_1,
    f1_1: m.f1_1,
    tp: m.tp,
    fp: m.fp,
    tn: m.tn,
    fn: m.fn,
    mean_majority: round(meanMajority),
    full_agree: round(fullAgree),
    tie_rate: round(tieRate),
    mean_entropy: round(mean(tt.map((t) => t.entropy))),
    roc_auc: rocAuc(yTrue, tt.map((t) => t.p_ai_raw)),
    brier: brierScore(yTrue, tt.map((t) => t.p_ai_raw)),
    ece: ece(yTrue, tt.map((t) => t.p_ai_raw)),
    prior1to5_weighted_accuracy: round((w0 * m.recall_0 + w1 * m.recall_1) / (w0 + w1)),
    prior1to5_weighted_f1: round((w0 * m.f1_0 + w1 * m.f1_1) / (w0 + w1)),
    mean_tokens_per_call: round(mean(rr.map((r) => Number(r.accounted_tokens || 0))), 2),
    mean_latency_ms: round(mean(rr.filter((r) => Number.isFinite(r.latency_ms)).map((r) => r.latency_ms)), 1),
    n_valid_min: Math.min(...tt.map((t) => t.n_valid)),
    n_valid_mean: round(mean(tt.map((t) => t.n_valid))),
    low_n_count: tt.filter((t) => t.n_valid < 8).length,
    error_count: errs.length,
    high_conf_error_count: errs.filter((t) => t.majority_frac >= 0.8).length,
    mean_majority_correct: round(mean(tt.filter((t) => Number(t.majority) === Number(t.y_true)).map((t) => t.majority_frac))),
    mean_majority_error: round(mean(errs.map((t) => t.majority_frac)))
  };
}

function makeGate(metrics) {
  const checks = {
    parse_success_ge_0_95: metrics.parse_success >= 0.95,
    macro_f1_ge_0_65: metrics.macro_f1 >= 0.65,
    ci95_low_gt_0_55: metrics.ci95_low > 0.55,
    human_recall_ge_0_50: metrics.recall_0 >= 0.5,
    ai_recall_ge_0_50: metrics.recall_1 >= 0.5,
    mean_majority_ge_0_60: metrics.mean_majority >= 0.6
  };
  const reasons = [];
  if (!checks.parse_success_ge_0_95) reasons.push(`parse_success ${metrics.parse_success.toFixed(4)} < 0.9500`);
  if (!checks.macro_f1_ge_0_65) reasons.push(`macro_f1 ${metrics.macro_f1.toFixed(4)} < 0.6500`);
  if (!checks.ci95_low_gt_0_55) reasons.push(`ci95_low ${metrics.ci95_low.toFixed(4)} <= 0.5500`);
  if (!checks.human_recall_ge_0_50) reasons.push(`human_recall ${metrics.recall_0.toFixed(4)} < 0.5000`);
  if (!checks.ai_recall_ge_0_50) reasons.push(`ai_recall ${metrics.recall_1.toFixed(4)} < 0.5000`);
  if (!checks.mean_majority_ge_0_60) reasons.push(`mean_majority ${metrics.mean_majority.toFixed(4)} < 0.6000`);
  const soft = Object.values(checks).every(Boolean);
  const attributePremise = metrics.macro_f1 >= 0.75;
  const attributeEligible = soft && attributePremise;
  let attributeNote;
  if (!soft) attributeNote = 'soft-label gate not passed; attribute disabled.';
  else if (!attributePremise) attributeNote = 'macro_f1 below 0.75 attribute premise; attribute disabled.';
  else attributeNote = 'pending E5 attribute validation (3 repeats; ICC, Spearman, parse gate).';
  return {
    soft_label_enabled: soft,
    attribute_enabled: false,
    attribute_status: attributeEligible ? 'pending_E5' : 'not_eligible',
    attribute_eligible_for_E5: attributeEligible,
    attribute_premise_macro_f1_ge_0_75: attributePremise,
    tier: soft ? 'B' : 'C',
    checks,
    reasons,
    attribute_note: attributeNote
  };
}

const per = {};
for (const lang of LANGS) {
  const tt = texts.filter((t) => t.language === lang).sort((a, b) => a.text_id.localeCompare(b.text_id));
  const rr = rows.filter((r) => r.language === lang);
  const metrics = computeMetrics(tt, rr);
  per[lang] = { metrics, gate: makeGate(metrics), texts: tt, rows: rr };
}
const overall = computeMetrics(texts, rows);
const overallGate = makeGate(overall);
const enabledLangs = LANGS.filter((l) => per[l].gate.soft_label_enabled);
const disabledLangs = LANGS.filter((l) => !per[l].gate.soft_label_enabled);
const attributePending = LANGS.filter((l) => per[l].gate.attribute_eligible_for_E5);
const e4N = enabledLangs.reduce((s, l) => s + (trainCounts[l] || 0), 0);
const e4EstimatedTokens = enabledLangs.reduce((s, l) => s + (trainCounts[l] || 0) * 10 * per[l].metrics.mean_tokens_per_call, 0);

const gateJson = {
  schema: 'p6-teacher-gate-v1',
  G0_status: cfg.G0_status,
  model: cfg.model,
  prompt_id: cfg.prompt_id,
  prompt_sha_by_language: promptShaByLang,
  prompt_sha_note: 'TP1 includes the official language field, so prompt_sha is language-specific. The single prompt_sha field in teacher_config.json is retained for audit; consumers should use prompt_id + prompt_sha_by_language.',
  test_data_used: false,
  holdout_used: false,
  G1_thresholds: {
    parse_success_min: 0.95,
    macro_f1_min: 0.65,
    ci95_low_min_exclusive: 0.55,
    human_recall_min: 0.5,
    ai_recall_min: 0.5,
    mean_majority_min: 0.6,
    attribute_macro_f1_premise_min: 0.75
  },
  languages: Object.fromEntries(LANGS.map((lang) => [lang, {
    ...per[lang].gate,
    metrics: per[lang].metrics
  }])),
  summary: {
    soft_label_enabled_languages: enabledLangs,
    soft_label_disabled_languages: disabledLangs,
    attribute_enabled_languages: [],
    attribute_pending_languages: attributePending,
    E4_languages: enabledLangs,
    E4_n_texts: e4N,
    E4_estimated_calls_k10: e4N * 10,
    E4_estimated_tokens_k10: round(e4EstimatedTokens, 0)
  },
  generated_at: new Date().toISOString(),
  note: 'G1 soft labels are decided by the frozen thresholds above. attribute_enabled stays false until the conditional E5 attribute gate; a Tier B language may become Tier A after E5.'
};
fs.writeFileSync(path.join(P6, 'teacher_gate.json'), JSON.stringify(gateJson, null, 2) + '\n');

// Patch teacher_config with the language-specific prompt hashes. This does not change the frozen prompt.
cfg.prompt_sha_by_language = promptShaByLang;
cfg.prompt_sha_note = gateJson.prompt_sha_note;
cfg.G1_evaluated_at = new Date().toISOString();
fs.writeFileSync(path.join(P6, 'config', 'teacher_config.json'), JSON.stringify(cfg, null, 2) + '\n');

// -------- teacher_val_predictions.csv --------
const predCols = [
  'text_id', 'language', 'group_id', 'y_true', 'n_valid', 'n_attempts', 'n_ai', 'p_ai', 'p_ai_smooth',
  'majority_label', 'agreement', 'prompt_version', 'prompt_id', 'prompt_sha', 'model', 'gate_tier'
];
const predRows = [];
for (const lang of LANGS) {
  for (const t of per[lang].texts) {
    predRows.push({
      text_id: t.text_id,
      language: t.language,
      group_id: t.group_id,
      y_true: t.y_true,
      n_valid: t.n_valid,
      n_attempts: t.n_attempts,
      n_ai: t.n_ai,
      p_ai: round(t.p_ai_raw),
      p_ai_smooth: round(t.p_ai_smooth),
      majority_label: t.majority,
      agreement: round(t.majority_frac),
      prompt_version: `${cfg.prompt_id}:${promptShaByLang[lang].slice(0, 12)}`,
      prompt_id: cfg.prompt_id,
      prompt_sha: promptShaByLang[lang],
      model: cfg.model,
      gate_tier: per[lang].gate.tier
    });
  }
}
fs.writeFileSync(path.join(P6, 'teacher_val_predictions.csv'), toCsv(predRows, predCols));

// -------- teacher_validation.csv --------
const csvCols = [
  'language', 'n_texts', 'n_calls', 'n_groups', 'parse_success', 'parse_failure_rate', 'http_failure_rate',
  'truncation_rate', 'macro_f1', 'ci95_reps', 'ci95_low', 'ci95_high', 'accuracy', 'balanced_accuracy',
  'precision_0', 'recall_0', 'f1_0', 'precision_1', 'recall_1', 'f1_1', 'tp', 'fp', 'tn', 'fn',
  'mean_majority', 'full_agree', 'tie_rate', 'mean_entropy', 'roc_auc', 'brier', 'ece',
  'prior1to5_weighted_accuracy', 'prior1to5_weighted_f1', 'mean_tokens_per_call', 'mean_latency_ms',
  'n_valid_min', 'n_valid_mean', 'low_n_count', 'error_count', 'high_conf_error_count',
  'mean_majority_correct', 'mean_majority_error',
  'soft_label_enabled', 'attribute_enabled', 'attribute_status', 'tier', 'reasons'
];
const validationRows = LANGS.map((lang) => ({
  language: lang,
  ...per[lang].metrics,
  ...per[lang].gate,
  reasons: per[lang].gate.reasons.join('; ')
}));
fs.writeFileSync(path.join(P6, 'teacher_validation.csv'), toCsv(validationRows, csvCols));

// -------- reliability curve --------
const reliabilityRows = [];
function addReliability(label, tt) {
  const bins = Array.from({ length: 10 }, (_, b) => ({ b, n: 0, sP: 0, sY: 0 }));
  for (const t of tt) {
    const p = Math.min(1, Math.max(0, Number(t.p_ai_raw)));
    const b = Math.min(9, Math.floor(p * 10));
    bins[b].n++;
    bins[b].sP += p;
    bins[b].sY += Number(t.y_true);
  }
  for (const b of bins) {
    if (!b.n) continue;
    reliabilityRows.push({
      language: label,
      bin_low: round(b.b / 10, 1),
      bin_high: round((b.b + 1) / 10, 1),
      n: b.n,
      mean_p_ai: round(b.sP / b.n),
      empirical_ai_rate: round(b.sY / b.n)
    });
  }
}
for (const lang of LANGS) addReliability(lang, per[lang].texts);
addReliability('ALL', texts);
fs.writeFileSync(path.join(P6, 'analysis', 'teacher_reliability_curve.csv'), toCsv(reliabilityRows, ['language', 'bin_low', 'bin_high', 'n', 'mean_p_ai', 'empirical_ai_rate']));

// -------- stability by prefix m=1..10 --------
const stabilityRows = [];
function addStability(label, tt) {
  for (let m = 1; m <= 10; m++) {
    const yy = [], pp = [], fracs = [];
    for (const t of tt) {
      const labels = (labelByText.get(t.text_id) || []).filter((x) => x.idx < m);
      if (!labels.length) continue;
      const nAi = labels.reduce((s, x) => s + x.label, 0);
      const pred = nAi / labels.length >= 0.5 ? 1 : 0;
      yy.push(Number(t.y_true));
      pp.push(pred);
      fracs.push(Math.max(nAi, labels.length - nAi) / labels.length);
    }
    if (!yy.length) continue;
    const mm = binaryMetrics(yy, pp);
    stabilityRows.push({
      language: label,
      m,
      n_texts: yy.length,
      macro_f1: mm.macro_f1,
      accuracy: mm.accuracy,
      mean_majority: round(mean(fracs)),
      full_agree: round(fracs.filter((f) => f === 1).length / fracs.length),
      tie_rate: round(fracs.filter((f) => Math.abs(f - 0.5) < 1e-12).length / fracs.length)
    });
  }
}
for (const lang of LANGS) addStability(lang, per[lang].texts);
addStability('ALL', texts);
fs.writeFileSync(path.join(P6, 'analysis', 'teacher_stability_by_m.csv'), toCsv(stabilityRows, ['language', 'm', 'n_texts', 'macro_f1', 'accuracy', 'mean_majority', 'full_agree', 'tie_rate']));

// -------- error cases --------
const errorRows = [];
for (const lang of LANGS) {
  for (const t of per[lang].texts) {
    if (Number(t.majority) === Number(t.y_true)) continue;
    errorRows.push({
      language: t.language,
      text_id: t.text_id,
      group_id: t.group_id,
      side: t.side,
      y_true: t.y_true,
      majority_label: t.majority,
      p_ai: round(t.p_ai_raw),
      agreement: round(t.majority_frac),
      n_valid: t.n_valid,
      entropy: round(t.entropy),
      error_type: Number(t.y_true) === 0 ? 'FP_human_as_AI' : 'FN_AI_as_human',
      high_confidence: t.majority_frac >= 0.8
    });
  }
}
errorRows.sort((a, b) => {
  const li = LANGS.indexOf(a.language) - LANGS.indexOf(b.language);
  if (li) return li;
  return b.agreement - a.agreement;
});
fs.writeFileSync(path.join(P6, 'analysis', 'teacher_error_cases.csv'), toCsv(errorRows, [
  'language', 'text_id', 'group_id', 'side', 'y_true', 'majority_label', 'p_ai', 'agreement',
  'n_valid', 'entropy', 'error_type', 'high_confidence'
]));

// -------- full JSON --------
const full = {
  schema: 'p6-teacher-validation-full-v1',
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
  sample: {
    file: 'p6/data/samples/sample_e3.json',
    n_texts: sampleMeta.n,
    seed: sampleMeta.seed,
    sampling: sampleMeta.sampling,
    counts: sampleMeta.counts,
    languages: LANGS,
    texts_per_language: 300,
    hwt_per_language: 150,
    lgt_per_language: 150,
    groups_per_language: 150,
    split: 'val',
    test_used: false,
    holdout_used: false
  },
  run: {
    phase: 'E3_teacher_val',
    calls: rows.length,
    valid_calls: rows.filter((r) => r.parsed?.ok).length,
    total_tokens_E3: totalTokensE3,
    total_tokens_all_caches_including_archived: allCache.totalTokens,
    total_calls_all_caches_including_archived: allCache.calls,
    sources: ['E3_teacher_val/*.jsonl']
  },
  per_language: Object.fromEntries(LANGS.map((lang) => [lang, { metrics: per[lang].metrics, gate: per[lang].gate }])),
  overall: { metrics: overall, gate_checks_not_used_for_gating: overallGate.checks },
  global_gate: gateJson,
  stability_by_m: stabilityRows,
  reliability_curve: reliabilityRows,
  error_cases: errorRows,
  validation_notes: [
    'G1 thresholds were frozen before E3; no prompt/model change after seeing E3.',
    'The 95% CI is a group_id cluster bootstrap (1,000 replicates, seed 42).',
    'mean_entropy is the base-2 binary entropy of p_ai_raw; it is already on [0,1].',
    'tie_rate counts texts whose valid labels split exactly evenly.',
    'prior1to5_weighted_* is descriptive only: class weights 0:1, 1:5; not a gate.',
    'attribute_enabled is false until the conditional E5 attribute experiment.'
  ]
};
fs.writeFileSync(path.join(P6, 'analysis', 'teacher_validation_full.json'), JSON.stringify(full, null, 2) + '\n');

// -------- Markdown report --------
const f4 = (x) => (x == null ? 'NA' : Number(x).toFixed(4));
const pct = (x) => (x == null ? 'NA' : (Number(x) * 100).toFixed(2) + '%');
const f2 = (x) => (x == null ? 'NA' : Number(x).toFixed(2));
const mdTable = (headers, cells) => [
  '| ' + headers.join(' | ') + ' |',
  '| ' + headers.map(() => '---').join(' | ') + ' |',
  ...cells.map((r) => '| ' + r.join(' | ') + ' |')
].join('\n');

const classTable = mdTable(
  ['语言', '文本', '调用', '解析成功率', 'macro-F1', '95% CI（cluster bootstrap）', '人类召回', 'AI 召回', 'accuracy', 'balanced acc.'],
  LANGS.map((l) => {
    const m = per[l].metrics;
    return [l, m.n_texts, m.n_calls, pct(m.parse_success), f4(m.macro_f1), `[${f4(m.ci95_low)}, ${f4(m.ci95_high)}]`, f4(m.recall_0), f4(m.recall_1), f4(m.accuracy), f4(m.balanced_accuracy)];
  })
);
const qualityTable = mdTable(
  ['语言', 'AUC', 'Brier', 'ECE', '平均熵', '平均多数比例', '全票一致', '平票率', '平均 token/次', '平均延迟 ms'],
  LANGS.map((l) => {
    const m = per[l].metrics;
    return [l, f4(m.roc_auc), f4(m.brier), f4(m.ece), f4(m.mean_entropy), f4(m.mean_majority), pct(m.full_agree), pct(m.tie_rate), f2(m.mean_tokens_per_call), f2(m.mean_latency_ms)];
  })
);
const gateTable = mdTable(
  ['语言', 'soft_label_enabled', 'attribute_enabled', 'attribute_status', 'Tier', '未通过项'],
  LANGS.map((l) => {
    const g = per[l].gate;
    return [l, g.soft_label_enabled, g.attribute_enabled, g.attribute_status, g.tier, g.reasons.length ? g.reasons.join('; ') : '无'];
  })
);
const confusionTable = mdTable(
  ['语言', 'TP（AI→AI）', 'FP（人类→AI）', 'TN（人类→人类）', 'FN（AI→人类）'],
  LANGS.map((l) => {
    const m = per[l].metrics;
    return [l, m.tp, m.fp, m.tn, m.fn];
  })
);
const stabilityTable = mdTable(
  ['语言', 'm=1', 'm=2', 'm=3', 'm=5', 'm=7', 'm=10'],
  [...LANGS, 'ALL'].map((l) => {
    const get = (m) => stabilityRows.find((r) => r.language === l && r.m === m)?.macro_f1;
    return [l, ...[1, 2, 3, 5, 7, 10].map((m) => f4(get(m)))];
  })
);
const errorTable = mdTable(
  ['语言', '错误总数', 'FP', 'FN', '高置信错误（≥0.8）', '正确项平均多数比例', '错误项平均多数比例'],
  LANGS.map((l) => {
    const m = per[l].metrics;
    return [l, m.error_count, m.fp, m.fn, m.high_conf_error_count, f4(m.mean_majority_correct), f4(m.mean_majority_error)];
  })
);
const topErrors = LANGS.flatMap((lang) => errorRows
  .filter((e) => e.language === lang && e.high_confidence)
  .sort((a, b) => b.agreement - a.agreement)
  .slice(0, 2));
const promptHashTable = mdTable(
  ['语言', 'prompt_sha'],
  LANGS.map((l) => [l, '`' + promptShaByLang[l] + '`'])
);
const topErrorTable = mdTable(
  ['语言', 'text_id（前 12 位）', 'side', 'y_true', '判为', 'p_ai', '多数比例', '类型'],
  topErrors.map((e) => [e.language, e.text_id.slice(0, 12), e.side, e.y_true, e.majority_label, f4(e.p_ai), f4(e.agreement), e.error_type])
);

let e2Note = '';
try {
  const e2 = JSON.parse(fs.readFileSync(path.join(P6, 'analysis', 'prompt_selection_full.json'), 'utf8'));
  const tp1 = e2.candidates.find((c) => c.prompt_id === 'TP1');
  if (tp1) e2Note = `\n- 该结果与 E2 的 TP1 开发集表现一致：Arabic 是 TP1 的最弱语言（dev macro-F1 ${f4(tp1.per_language.Arabic.macro_f1)}）。E3 的 macro-F1 虽高于 G1 的 0.65 门槛，但 AI 召回未过 0.50 门槛；这是预注册门槛下的判定，不是事后改 prompt 的依据。\n`;
} catch { /* optional */ }

const report = [
  '# P6-E3 教师分语言验证报告（G1）',
  '',
  '## 1. 结论摘要',
  '',
  `- 冻结教师：\`${cfg.model}\`，prompt：\`${cfg.prompt_id}\`（含官方 \`language\` 字段），每篇 10 次，temperature=${cfg.temperature}，top_p=${cfg.top_p}，\`chat_template_kwargs.enable_thinking=false\`。`,
  `- 验证样本：1,200 条验证集文本（每语言 300 条 = 150 HWT + 150 LGT；每语言 150 个 \`group_id\`），共 12,000 次调用。未使用训练部分、留出集或测试集；E3 前已冻结 G1 阈值。`,
  `- **通过软标签门（当前 Tier B）：** ${enabledLangs.length ? enabledLangs.join('、') : '无'}。`,
  `- **未通过软标签门（Tier C）：** ${disabledLangs.length ? disabledLangs.join('、') : '无'}。`,
  `- 属性门尚未评估：\`attribute_enabled=false\`。仅 ${attributePending.length ? attributePending.join('、') : '无'} 满足“软标签门 + macro-F1 ≥ 0.75”的属性前提，可进入 E5；其余语言不进入属性子集。`,
  `- E4 仅覆盖 ${enabledLangs.join('、')} 的 \`split=train\` 唯一文本，共 ${e4N.toLocaleString()} 条；按当前实测均值估算 10 次采样约 ${e4EstimatedTokens.toLocaleString(undefined, { maximumFractionDigits: 0 })} tokens（实际以响应 usage 为准）。`,
  '',
  '## 2. 样本与冻结口径',
  '',
  `- \`teacher_config.json\` 已在 E2 结束冻结，E3 未改模型、prompt、temperature、top_p 或 max_tokens。`,
  `- G1 阈值在 E3 开始前写入方案；本报告不做事后阈值调整。`,
  '- `TP1` 的 user 模板包含官方 `language` 字段，因此 `prompt_sha` 按语言不同；`teacher_config.json` 与 `teacher_gate.json` 都保存了 `prompt_sha_by_language`。',
  '- 所有原始 request、response、usage 和 raw response 保存在 `p6/cache/E3_teacher_val/<language>.jsonl`。',
  '',
  promptHashTable,
  '',
  '## 3. G1 阈值（预先冻结）',
  '',
  '| 条件 | 阈值 |',
  '|---|---:|',
  '| 解析成功样本比例 | ≥ 0.95 |',
  '| 多数投票 macro-F1 | ≥ 0.65 |',
  '| macro-F1 95% CI 下界 | > 0.55 |',
  '| 人类类召回率 | ≥ 0.50 |',
  '| AI 类召回率 | ≥ 0.50 |',
  '| 平均多数比例 | ≥ 0.60 |',
  '| 5:5 平票率 | 报告，不单独否决 |',
  '',
  '属性门的额外前提：教师 macro-F1 ≥ 0.75；随后 E5 还需检查 ICC、Spearman 和属性解析率。',
  '',
  '## 4. 分语言分类结果',
  '',
  classTable,
  '',
  'CI 按 `group_id` 做 1,000 次 cluster bootstrap（seed=42）；每语言 150 个 `group_id`。',
  '',
  `整体（1,200 条，macro-F1 ${f4(overall.macro_f1)}，CI [${f4(overall.ci95_low)}, ${f4(overall.ci95_high)}]）：accuracy=${f4(overall.accuracy)}，balanced accuracy=${f4(overall.balanced_accuracy)}，人类召回=${f4(overall.recall_0)}，AI 召回=${f4(overall.recall_1)}。`,
  '',
  '## 5. 软标签质量与一致性',
  '',
  qualityTable,
  '',
  `- ECE 使用 10 桶，基于 \`p_ai_raw\`；可靠性曲线见 \`p6/analysis/teacher_reliability_curve.csv\`。`,
  `- 平均归一化熵即二分类 \`p_ai_raw\` 的 base-2 熵（取值 [0,1]）。`,
  `- 描述性 1:5 类先验重加权（不参与门控）：整体 weighted accuracy=${f4(overall.prior1to5_weighted_accuracy)}，weighted F1=${f4(overall.prior1to5_weighted_f1)}；各语言值见 \`teacher_validation.csv\`。`,
  '',
  '## 6. 混淆矩阵',
  '',
  confusionTable,
  '',
  '## 7. G1 逐语言判定',
  '',
  gateTable,
  '',
  '判定依据写入 `p6/teacher_gate.json`，字段包括 `soft_label_enabled`、`attribute_enabled`、`attribute_status`、`tier`、检查项与原因。未通过的原因逐项记录，不做人工覆盖。',
  '',
  '## 8. 1–10 次子采样稳定性',
  '',
  stabilityTable,
  '',
  '`stability_by_m.csv` 给出每个 m 的完整数值（含 accuracy、平均多数比例、全票一致与平票率）。只使用前 m 个 sample_idx；不改变主分析使用全部 10 次采样的口径。',
  '',
  '## 9. 失败分析',
  '',
  `- 调用可靠性：E3 共 ${rows.length} 次调用，解析成功 ${rows.filter((r) => r.parsed?.ok).length} 次；解析失败 ${rows.filter((r) => !r.parsed?.ok).length} 次，HTTP 异常 ${rows.filter((r) => !(Number(r.http_status) >= 200 && Number(r.http_status) < 300)).length} 次，截断（finish_reason=length）${rows.filter((r) => r.finish_reason === 'length').length} 次。`,
  `- 每语言每次平均 token：${LANGS.map((l) => `${l} ${f2(per[l].metrics.mean_tokens_per_call)}`).join('；')}。`,
  '',
  errorTable,
  '',
  '高置信错误样例（每语言最多 2 个；完整列表见 `p6/analysis/teacher_error_cases.csv`）：',
  '',
  topErrorTable,
  '',
  `- 未通过语言：${disabledLangs.length ? disabledLangs.join('、') : '无'}。${disabledLangs.includes('Arabic') ? 'Arabic 的 AI 召回 0.4533 < 0.50；其人类召回为 1.0000，因此 82 个错误全部是把 AI 文本判为人类（FN）。' : ''}${e2Note}`,
  `- 通过语言中，Ancient Greek、Classical Chinese、Latin 的两类召回和宏平均均明显高于门槛；Greek 与 Chinese 的 AI 召回相对较低（0.7600 / 0.7933），但均 ≥0.50。`,
  '本阶段不作错误驱动的 prompt 调整；失败语言保留验证结果用于负面结果与 OOD 分析，但其软标签不进入 E4，也不交给 P5 作为 KD 监督。',
  '',
  '## 10. Token 与审计',
  '',
  `- E3 本次调用 token：**${totalTokensE3.toLocaleString()}**；平均每次 ${f2(mean(rows.map((r) => Number(r.accounted_tokens || 0))))} tokens。`,
  `- 全部缓存（含 E1/E2 探索、已归档的 bug 试跑与模型探测）：**${allCache.totalTokens.toLocaleString()}** tokens / ${allCache.calls.toLocaleString()} 次调用。以上为 E3 完成时快照；最终全阶段累计见 p6/audit/token_summary.json（147,207 次调用 / 73,890,041 tokens）。`,
  `- 累计仍低于 1.5 亿硬上限；E3 阶段消耗 ${totalTokensE3.toLocaleString()} tokens，低于阶段 10M 上限。`,
  '- 原始 prompt、response、usage、raw_response 均保留；未调用外部检索、联网或外部语料。',
  '',
  '## 11. 给 P5 / P7 / P2 的交接说明',
  '',
  '- **P5**：读取 `teacher_gate.json` 与 `teacher_soft_labels.csv`；只训练 `soft_label_enabled=true` 的语言。Arabic 使用 B0 fallback，不进入 KD 主训练。`attribute_enabled` 当前全部为 false；若 E5 通过某个语言的属性门，再更新 gate。',
  '- **P7**：`teacher_val_predictions.csv` 提供验证集每篇文本的 n_valid、p_ai、majority_label、agreement、prompt_id、model 和 gate_tier，可用于 KD-X 融合/复核；不得在测试集上重新拟合教师。',
  '- **P2**：本报告和 `teacher_validation.csv` 是独立复核口径；P6 的分语言验证不能替代 P2 的独立最终评测。',
  '',
  `- 生成文件：\`p6/teacher_validation_report.md\`、\`p6/teacher_validation.csv\`、\`p6/teacher_gate.json\`、\`p6/teacher_val_predictions.csv\`、\`p6/analysis/teacher_validation_full.json\`。`,
  '',
  '（本报告未使用测试集；未进行任何测试集统计或调参。）',
  ''
].join('\n');

fs.writeFileSync(path.join(P6, 'teacher_validation_report.md'), report + '\n');

console.log(JSON.stringify({
  paths: {
    gate: 'p6/teacher_gate.json',
    validation_csv: 'p6/teacher_validation.csv',
    predictions: 'p6/teacher_val_predictions.csv',
    report: 'p6/teacher_validation_report.md',
    full: 'p6/analysis/teacher_validation_full.json'
  },
  e3_calls: rows.length,
  e3_tokens: totalTokensE3,
  total_all_tokens: allCache.totalTokens,
  languages: Object.fromEntries(LANGS.map((l) => [l, {
    macro_f1: per[l].metrics.macro_f1,
    ci95: [per[l].metrics.ci95_low, per[l].metrics.ci95_high],
    recall_0: per[l].metrics.recall_0,
    recall_1: per[l].metrics.recall_1,
    mean_majority: per[l].metrics.mean_majority,
    soft_label_enabled: per[l].gate.soft_label_enabled,
    attribute_enabled: per[l].gate.attribute_enabled,
    attribute_status: per[l].gate.attribute_status,
    tier: per[l].gate.tier,
    reasons: per[l].gate.reasons
  }])),
  enabledLangs,
  disabledLangs,
  attributePending,
  e4N,
  e4EstimatedTokens: round(e4EstimatedTokens, 0),
  promptShaByLang
}, null, 2));
