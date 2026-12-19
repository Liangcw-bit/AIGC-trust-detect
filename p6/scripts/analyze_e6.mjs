import fs from 'node:fs';
import path from 'node:path';
import {
  P6, ensureDirs, loadPhaseCache
} from './lib.mjs';
import {
  binaryMetrics, brierScore, ece, mean, round, quantile, toCsv
} from './metrics.mjs';

ensureDirs();

const LANGS = ['Ancient Greek', 'Arabic', 'Classical Chinese', 'Latin'];
const ENABLED = ['Ancient Greek', 'Classical Chinese', 'Latin'];
const BUCKET_ORDER = ['unanimous_10of10', 'high_8to9of10', 'medium_6to7of10', 'tie_5of10'];

function agreementBucket(mf) {
  if (mf >= 1 - 1e-9) return 'unanimous_10of10';
  if (mf >= 0.8 - 1e-9) return 'high_8to9of10';
  if (mf >= 0.6 - 1e-9) return 'medium_6to7of10';
  if (Math.abs(mf - 0.5) < 1e-9) return 'tie_5of10';
  return 'other';
}

function parseCsvLine(line) {
  // Minimal CSV parser sufficient for the P6 aggregate tables (supports quoted commas).
  const out = [];
  let cur = '', inQ = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQ) {
      if (ch === '"') {
        if (line[i + 1] === '"') { cur += '"'; i++; }
        else inQ = false;
      } else cur += ch;
    } else if (ch === '"') inQ = true;
    else if (ch === ',') { out.push(cur); cur = ''; }
    else cur += ch;
  }
  out.push(cur);
  return out;
}
function readCsv(file) {
  const lines = fs.readFileSync(file, 'utf8').trimEnd().split('\n');
  const head = parseCsvLine(lines[0]);
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const cells = parseCsvLine(lines[i]);
    const o = {};
    for (let j = 0; j < head.length; j++) o[head[j]] = cells[j] ?? '';
    rows.push(o);
  }
  return { head, rows };
}

function safeMetrics(yy, pp) {
  if (!yy.length) return null;
  return binaryMetrics(yy, pp);
}

// ============================================================
// 1. E3 validation: sampling curve with Brier/ECE (rebuilt from E3 cache)
// ============================================================
const e3Rows = loadPhaseCache('E3_teacher_val');
if (e3Rows.length !== 12000) throw new Error(`E3 calls=${e3Rows.length}, expected 12000`);
const e3ByText = new Map();
for (const r of e3Rows) {
  if (!e3ByText.has(r.text_id)) e3ByText.set(r.text_id, {
    text_id: r.text_id, group_id: r.group_id, language: r.language,
    split: r.split, side: r.side, y_true: Number(r.y_true), labels: []
  });
  if (r.parsed?.ok && (r.parsed.label === 0 || r.parsed.label === 1)) {
    e3ByText.get(r.text_id).labels.push({ idx: Number(r.sample_idx), label: Number(r.parsed.label) });
  }
}
const e3Texts = [...e3ByText.values()];
if (e3Texts.length !== 1200) throw new Error(`E3 texts=${e3Texts.length}, expected 1200`);
if (e3Texts.some((t) => t.split !== 'val')) throw new Error('E3 contains non-val text');
const e3PresentLangs = LANGS.filter((l) => e3Texts.some((t) => t.language === l));
if (e3PresentLangs.join('|') !== LANGS.join('|')) throw new Error('E3 language mismatch');

const stabilityRows = [];
function addStability(scope, tt) {
  for (let m = 1; m <= 10; m++) {
    const yy = [], pp = [], probs = [], fracs = [], ents = [];
    for (const t of tt) {
      const labels = t.labels.filter((x) => x.idx < m);
      if (!labels.length) continue;
      const nAi = labels.reduce((s, x) => s + x.label, 0);
      const p = nAi / labels.length;
      const pred = p >= 0.5 ? 1 : 0;
      yy.push(t.y_true);
      pp.push(pred);
      probs.push(p);
      const frac = Math.max(nAi, labels.length - nAi) / labels.length;
      fracs.push(frac);
      ents.push(-([p, 1 - p].filter((x) => x > 0).reduce((s, x) => s + x * Math.log2(x), 0)));
    }
    const mm = binaryMetrics(yy, pp);
    stabilityRows.push({
      scope,
      m,
      n_texts: yy.length,
      macro_f1: mm.macro_f1,
      accuracy: mm.accuracy,
      balanced_accuracy: mm.balanced_accuracy,
      brier: brierScore(yy, probs),
      ece: ece(yy, probs),
      mean_majority: round(mean(fracs)),
      full_agree: round(fracs.filter((f) => f === 1).length / fracs.length),
      tie_rate: round(fracs.filter((f) => Math.abs(f - 0.5) < 1e-12).length / fracs.length),
      mean_entropy: round(mean(ents))
    });
  }
}
for (const lang of LANGS) addStability(lang, e3Texts.filter((t) => t.language === lang));
addStability('ALL', e3Texts);
fs.writeFileSync(path.join(P6, 'analysis', 'e6_stability_by_m.csv'), toCsv(stabilityRows, [
  'scope', 'm', 'n_texts', 'macro_f1', 'accuracy', 'balanced_accuracy', 'brier', 'ece',
  'mean_majority', 'full_agree', 'tie_rate', 'mean_entropy'
]));

// ============================================================
// 2. Validation uncertainty buckets (m=10, from E3 cache)
// ============================================================
const valBucketRows = [];
function addValBuckets(scope, tt) {
  const groups = new Map(BUCKET_ORDER.map((b) => [b, []]));
  for (const t of tt) {
    const labels = t.labels.filter((x) => x.idx < 10);
    if (!labels.length) continue;
    const nAi = labels.reduce((s, x) => s + x.label, 0);
    const p = nAi / labels.length;
    const pred = p >= 0.5 ? 1 : 0;
    const frac = Math.max(nAi, labels.length - nAi) / labels.length;
    const ent = -([p, 1 - p].filter((x) => x > 0).reduce((s, x) => s + x * Math.log2(x), 0));
    const b = agreementBucket(frac);
    if (!groups.has(b)) groups.set(b, []);
    groups.get(b).push({ y_true: t.y_true, pred, p, frac, ent });
  }
  for (const b of BUCKET_ORDER) {
    const arr = groups.get(b) || [];
    if (!arr.length) continue;
    const yy = arr.map((x) => x.y_true), pp = arr.map((x) => x.pred);
    const mm = binaryMetrics(yy, pp);
    valBucketRows.push({
      scope, bucket: b, n_texts: arr.length,
      pct: round(arr.length / tt.length),
      accuracy: mm.accuracy,
      macro_f1: new Set(yy).size < 2 ? null : mm.macro_f1,
      recall_0: mm.recall_0,
      recall_1: mm.recall_1,
      precision_0: mm.precision_0,
      precision_1: mm.precision_1,
      error_count: arr.filter((x) => x.pred !== x.y_true).length,
      high_conf_error_count: arr.filter((x) => x.pred !== x.y_true && x.frac >= 0.8).length,
      mean_p_ai: round(mean(arr.map((x) => x.p))),
      mean_entropy: round(mean(arr.map((x) => x.ent)))
    });
  }
}
for (const lang of LANGS) addValBuckets(lang, e3Texts.filter((t) => t.language === lang));
addValBuckets('ALL', e3Texts);
fs.writeFileSync(path.join(P6, 'analysis', 'validation_uncertainty_buckets.csv'), toCsv(valBucketRows, [
  'scope', 'bucket', 'n_texts', 'pct', 'accuracy', 'macro_f1', 'recall_0', 'recall_1',
  'precision_0', 'precision_1', 'error_count', 'high_conf_error_count', 'mean_p_ai', 'mean_entropy'
]));

// ============================================================
// 3. E4 train soft labels: uncertainty buckets + train-vs-true summary
// ============================================================
const softPath = path.join(P6, 'teacher_soft_labels.csv');
const { rows: softRows } = readCsv(softPath);
if (softRows.length !== 12600) throw new Error(`teacher_soft_labels rows=${softRows.length}, expected 12600`);
for (const r of softRows) {
  r.y_true = Number(r.y_true);
  r.majority_label = Number(r.majority_label);
  r.p_ai_raw = Number(r.p_ai_raw);
  r.p_ai_smooth = Number(r.p_ai_smooth);
  r.majority_frac = Number(r.majority_frac);
  r.entropy = Number(r.entropy);
  r.n_valid = Number(r.n_valid);
  r.n_ai = Number(r.n_ai);
  r.split = r.split || 'train';
}
const softByLang = {};
for (const r of softRows) {
  if (!softByLang[r.language]) softByLang[r.language] = [];
  softByLang[r.language].push(r);
}
if (softRows.some((r) => r.split !== 'train')) throw new Error('teacher_soft_labels contains non-train rows');
for (const lang of ENABLED) {
  if (!softByLang[lang] || softByLang[lang].length !== 4200) throw new Error(`E4 ${lang} rows=${softByLang[lang]?.length}, expected 4200`);
}

const e4Overall = {};
for (const scope of [...ENABLED, 'ALL']) {
  const arr = scope === 'ALL' ? softRows : softByLang[scope];
  const mm = binaryMetrics(arr.map((r) => r.y_true), arr.map((r) => r.majority_label));
  e4Overall[scope] = {
    n_texts: arr.length,
    accuracy_vs_true: mm.accuracy,
    macro_f1_vs_true: mm.macro_f1,
    recall_0: mm.recall_0,
    recall_1: mm.recall_1,
    mean_p_ai: round(mean(arr.map((r) => r.p_ai_raw))),
    predicted_ai_rate: round(arr.filter((r) => r.majority_label === 1).length / arr.length),
    true_ai_rate: round(arr.filter((r) => r.y_true === 1).length / arr.length),
    mean_majority_frac: round(mean(arr.map((r) => r.majority_frac))),
    full_agree_frac: round(arr.filter((r) => r.majority_frac === 1).length / arr.length),
    mean_entropy: round(mean(arr.map((r) => r.entropy))),
    strong_disagreement_count: arr.filter((r) => r.majority_label !== r.y_true && r.majority_frac >= 0.8).length,
    disagreement_count: arr.filter((r) => r.majority_label !== r.y_true).length,
    ok_count: arr.filter((r) => r.teacher_status === 'ok').length,
    low_n_count: arr.filter((r) => r.teacher_status === 'low_n').length,
    parse_failed_count: arr.filter((r) => r.teacher_status === 'parse_failed').length
  };
}

const e4BucketRows = [];
function addE4Buckets(scope, arr) {
  const groups = new Map(BUCKET_ORDER.map((b) => [b, []]));
  for (const r of arr) {
    const b = agreementBucket(r.majority_frac);
    if (!groups.has(b)) groups.set(b, []);
    groups.get(b).push(r);
  }
  for (const b of BUCKET_ORDER) {
    const g = groups.get(b) || [];
    if (!g.length) continue;
    const mm = binaryMetrics(g.map((x) => x.y_true), g.map((x) => x.majority_label));
    e4BucketRows.push({
      scope, bucket: b, n_texts: g.length,
      pct: round(g.length / arr.length),
      accuracy_vs_true: mm.accuracy,
      macro_f1_vs_true: new Set(g.map((x) => x.y_true)).size < 2 ? null : mm.macro_f1,
      recall_0: mm.recall_0,
      recall_1: mm.recall_1,
      error_count: g.filter((x) => x.majority_label !== x.y_true).length,
      high_conf_error_count: g.filter((x) => x.majority_label !== x.y_true && x.majority_frac >= 0.8).length,
      mean_p_ai: round(mean(g.map((x) => x.p_ai_raw))),
      mean_entropy: round(mean(g.map((x) => x.entropy))),
      true_ai_rate: round(g.filter((x) => x.y_true === 1).length / g.length)
    });
  }
}
for (const lang of ENABLED) addE4Buckets(lang, softByLang[lang]);
addE4Buckets('ALL', softRows);
fs.writeFileSync(path.join(P6, 'analysis', 'e4_uncertainty_buckets.csv'), toCsv(e4BucketRows, [
  'scope', 'bucket', 'n_texts', 'pct', 'accuracy_vs_true', 'macro_f1_vs_true', 'recall_0', 'recall_1',
  'error_count', 'high_conf_error_count', 'mean_p_ai', 'mean_entropy', 'true_ai_rate'
]));

// ============================================================
// 4. Group ordering: HWT vs LGT within the same group_id
// ============================================================
function computePairStats(pairs) {
  const nPairs = pairs.length;
  const nGroups = new Set(pairs.map((p) => `${p.language}|${p.group_id}`)).size;
  const nonTie = pairs.filter((p) => !p.tie);
  const groupMap = new Map();
  for (const p of pairs) {
    const k = `${p.language}|${p.group_id}`;
    if (!groupMap.has(k)) groupMap.set(k, []);
    groupMap.get(k).push(p);
  }
  const groupStats = [...groupMap.values()].map((g) => ({
    total: g.length,
    correct: g.filter((p) => p.ordering_correct === 1).length
  }));
  return {
    n_groups: nGroups,
    n_pairs: nPairs,
    pair_ordering_accuracy: round(mean(pairs.map((p) => p.ordering_correct))),
    non_tie_accuracy: nonTie.length ? round(mean(nonTie.map((p) => p.ordering_correct))) : null,
    tie_rate: round(pairs.filter((p) => p.tie).length / nPairs),
    mean_correct_pairs_per_group: round(mean(groupStats.map((g) => g.correct))),
    max_pairs_per_group: Math.max(...groupStats.map((g) => g.total)),
    groups_all_pairs_correct_rate: round(groupStats.filter((g) => g.correct === g.total).length / groupStats.length),
    groups_majority_correct_rate: round(groupStats.filter((g) => g.correct * 2 > g.total).length / groupStats.length),
    mean_gap: round(mean(pairs.map((p) => p.gap))),
    median_gap: round(quantile(pairs.map((p) => p.gap), 0.5))
  };
}

// 4a. E4 train: 700 groups/lang, each 1 HWT + 5 LGT => 10,500 pairs
const groups = new Map();
for (const r of softRows) {
  const k = `${r.language}|${r.group_id}`;
  if (!groups.has(k)) groups.set(k, { language: r.language, group_id: r.group_id, hwt: [], lgt: [], split: r.split });
  const g = groups.get(k);
  if (r.side === 'HWT') g.hwt.push(r); else if (r.side === 'LGT') g.lgt.push(r);
}
const pairRows = [];
for (const g of groups.values()) {
  if (g.hwt.length !== 1 || g.lgt.length !== 5) {
    throw new Error(`group ${g.group_id} has HWT=${g.hwt.length}, LGT=${g.lgt.length}`);
  }
  const h = g.hwt[0];
  for (const l of g.lgt) {
    const pH = round(h.p_ai_raw, 4), pL = round(l.p_ai_raw, 4);
    const gap = round(pL - pH, 4);
    pairRows.push({
      group_id: g.group_id,
      language: g.language,
      hwt_text_id: h.text_id,
      lgt_text_id: l.text_id,
      p_ai_hwt: pH,
      p_ai_lgt: pL,
      gap,
      ordering_correct: gap > 0 ? 1 : 0,
      split: 'train',
      tie: gap === 0 ? 1 : 0,
      hwt_teacher_status: h.teacher_status,
      lgt_teacher_status: l.teacher_status
    });
  }
}
pairRows.sort((a, b) => ENABLED.indexOf(a.language) - ENABLED.indexOf(b.language) ||
  a.group_id.localeCompare(b.group_id) || a.lgt_text_id.localeCompare(b.lgt_text_id));
if (pairRows.length !== 10500) throw new Error(`E4 group pairs=${pairRows.length}, expected 10500`);
fs.writeFileSync(path.join(P6, 'teacher_group_pairs.csv'), toCsv(pairRows, [
  'group_id', 'language', 'hwt_text_id', 'lgt_text_id', 'p_ai_hwt', 'p_ai_lgt', 'gap',
  'ordering_correct', 'split', 'tie', 'hwt_teacher_status', 'lgt_teacher_status'
]));

// 4b. E3 validation: 150 groups/lang, 1 HWT + 1 LGT per group => 600 pairs
const { rows: valPred } = readCsv(path.join(P6, 'teacher_val_predictions.csv'));
if (valPred.length !== 1200) throw new Error(`teacher_val_predictions rows=${valPred.length}, expected 1200`);
const valGroups = new Map();
for (const r of valPred) {
  const k = `${r.language}|${r.group_id}`;
  if (!valGroups.has(k)) valGroups.set(k, { language: r.language, group_id: r.group_id, hwt: [], lgt: [] });
  const g = valGroups.get(k);
  const side = Number(r.y_true) === 0 ? 'hwt' : 'lgt';
  g[side].push(r);
}
const valPairRows = [];
for (const g of valGroups.values()) {
  if (g.hwt.length !== 1 || g.lgt.length !== 1) {
    throw new Error(`val group ${g.group_id} has HWT=${g.hwt.length}, LGT=${g.lgt.length}`);
  }
  const pH = round(Number(g.hwt[0].p_ai), 4), pL = round(Number(g.lgt[0].p_ai), 4);
  const gap = round(pL - pH, 4);
  valPairRows.push({
    group_id: g.group_id, language: g.language,
    p_ai_hwt: pH, p_ai_lgt: pL, gap,
    ordering_correct: gap > 0 ? 1 : 0, tie: gap === 0 ? 1 : 0
  });
}

const orderingSummary = [];
for (const lang of [...ENABLED, 'ALL']) {
  const p = lang === 'ALL' ? pairRows : pairRows.filter((x) => x.language === lang);
  const s = computePairStats(p);
  orderingSummary.push({
    analysis_set: 'E4_train_5LGT_per_group', scope: lang, ...s
  });
}
for (const lang of [...ENABLED, 'ALL']) {
  const p = lang === 'ALL' ? valPairRows : valPairRows.filter((x) => x.language === lang);
  const s = computePairStats(p);
  // validation groups only have one LGT; all-pairs/majority fields coincide with pair accuracy.
  orderingSummary.push({
    analysis_set: 'E3_val_1LGT_per_group', scope: lang, ...s
  });
}
fs.writeFileSync(path.join(P6, 'analysis', 'group_ordering_summary.csv'), toCsv(orderingSummary, [
  'analysis_set', 'scope', 'n_groups', 'n_pairs', 'pair_ordering_accuracy', 'non_tie_accuracy',
  'tie_rate', 'mean_correct_pairs_per_group', 'max_pairs_per_group', 'groups_all_pairs_correct_rate',
  'groups_majority_correct_rate', 'mean_gap', 'median_gap'
]));

// ============================================================
// 5. Cost-benefit of extra sampling (validation curve + E3 token cost)
// ============================================================
const meanTokensByLang = {};
let totalE3Tokens = 0;
for (const lang of LANGS) {
  const rr = e3Rows.filter((r) => r.language === lang);
  meanTokensByLang[lang] = mean(rr.map((r) => Number(r.accounted_tokens || 0)));
  totalE3Tokens += rr.reduce((s, r) => s + Number(r.accounted_tokens || 0), 0);
}
const meanTokensEnabled = round(
  ENABLED.reduce((s, l) => s + meanTokensByLang[l] * e3Rows.filter((r) => r.language === l).length, 0) /
  ENABLED.reduce((s, l) => s + e3Rows.filter((r) => r.language === l).length, 0), 2
);
const trainTextsByLang = Object.fromEntries(ENABLED.map((l) => [l, softByLang[l].length]));
const trainTextsAll = ENABLED.reduce((s, l) => s + trainTextsByLang[l], 0);
function stat(scope, m) {
  return stabilityRows.find((r) => r.scope === scope && r.m === m);
}
function extraTokens(scope, mFrom, mTo) {
  if (scope === 'ALL') {
    return Math.round(ENABLED.reduce((s, l) => s + trainTextsByLang[l] * (mTo - mFrom) * meanTokensByLang[l], 0));
  }
  return Math.round(trainTextsByLang[scope] * (mTo - mFrom) * meanTokensByLang[scope]);
}
const costRows = [];
for (const scope of [...ENABLED, 'ALL']) {
  const nTrain = scope === 'ALL' ? trainTextsAll : trainTextsByLang[scope];
  const tokPerCall = scope === 'ALL' ? meanTokensEnabled : round(meanTokensByLang[scope], 2);
  const transitions = [];
  for (let m = 1; m < 10; m++) transitions.push([m, m + 1]);
  transitions.push([8, 10]);
  for (const [mFrom, mTo] of transitions) {
    const a = stat(scope, mFrom), b = stat(scope, mTo);
    const dF1 = round(b.macro_f1 - a.macro_f1);
    const dF1Rounded = dF1 == null ? null : Number((b.macro_f1 - a.macro_f1).toFixed(6));
    const extraCalls = nTrain * (mTo - mFrom);
    const extraTok = extraTokens(scope, mFrom, mTo);
    costRows.push({
      scope, m_from: mFrom, m_to: mTo, delta_macro_f1: dF1,
      delta_brier: round(b.brier - a.brier),
      delta_ece: round(b.ece - a.ece),
      delta_mean_majority: round(b.mean_majority - a.mean_majority),
      mean_tokens_per_call: tokPerCall,
      n_train_texts: nTrain,
      extra_calls_for_train: extraCalls,
      extra_tokens_for_train: extraTok,
      ['tokens_per_0.01_macro_f1']: (dF1Rounded != null && dF1Rounded > 0) ? Math.round(extraTok / (dF1Rounded * 100)) : null
    });
  }
}
fs.writeFileSync(path.join(P6, 'analysis', 'sampling_cost_benefit.csv'), toCsv(costRows, [
  'scope', 'm_from', 'm_to', 'delta_macro_f1', 'delta_brier', 'delta_ece', 'delta_mean_majority',
  'mean_tokens_per_call', 'n_train_texts', 'extra_calls_for_train', 'extra_tokens_for_train',
  'tokens_per_0.01_macro_f1'
]));

// ============================================================
// 6. Full JSON and markdown report
// ============================================================
function mdTable(headers, rows) {
  const out = ['| ' + headers.join(' | ') + ' |', '| ' + headers.map(() => '---').join(' | ') + ' |'];
  for (const r of rows) out.push('| ' + r.join(' | ') + ' |');
  return out.join('\n');
}
const fmt = (x, n = 4) => x == null ? 'NA' : (typeof x === 'number' ? x.toFixed(n) : String(x));

const full = {
  schema: 'p6-e6-stability-full-v1',
  generated_at: new Date().toISOString(),
  data_boundaries: {
    validation_source: 'p6/cache/E3_teacher_val (1,200 val texts = 300/lang: 150 HWT + 150 LGT; balanced)',
    train_source: 'p6/teacher_soft_labels.csv (E4, 12,600 train texts in 3 soft-label-enabled languages)',
    excluded_from_e6: ['Arabic (Tier C; no E4 soft labels)', 'holdout (not touched)', 'test (not touched)', 'E5 attributes (all attribute_enabled=false)'],
    api_calls: 0
  },
  stability_by_m: stabilityRows,
  validation_uncertainty_buckets: valBucketRows,
  e4_uncertainty_buckets: e4BucketRows,
  e4_overall: e4Overall,
  group_ordering_summary: orderingSummary,
  sampling_cost_benefit: costRows,
  caveats: [
    'E3 validation is a balanced 150 HWT + 150 LGT per-language sample; E4 train keeps the natural 1:5 HWT:LGT prior and its agreement/F1 numbers are descriptive, not an independent evaluation.',
    'Sampling-prefix stability uses only sample_idx < m, matching analyze_e3.mjs; main E4 labels use all 10 calls.',
    'E4 group ordering pairs are HWT vs each of the 5 LGTs in the same group_id (train only); 1:5 prior does not affect within-group ordering.',
    'E6 uses existing caches and aggregate tables only; no new API calls, no test data, no holdout.',
    'E5 attributes failed the frozen attribute gate for all evaluated languages, so no attribute-based stability claim is made.'
  ]
};
fs.writeFileSync(path.join(P6, 'analysis', 'e6_full.json'), JSON.stringify(full, null, 2) + '\n');

// ---- markdown ----
const stTable = [];
for (const lang of [...ENABLED, 'ALL']) {
  for (const m of [4, 6, 8, 10]) {
    const r = stat(lang, m);
    stTable.push([lang, m, fmt(r.macro_f1), fmt(r.brier), fmt(r.ece), fmt(r.mean_majority), fmt(r.full_agree)]);
  }
}
const cbTable = [];
for (const scope of [...ENABLED, 'ALL']) {
  for (const [mf, mt] of [[8, 9], [9, 10], [8, 10]]) {
    const r = costRows.find((x) => x.scope === scope && x.m_from === mf && x.m_to === mt);
    const tpf = r['tokens_per_0.01_macro_f1'];
    cbTable.push([scope, `${mf}→${mt}`, fmt(r.delta_macro_f1), fmt(r.delta_brier), r.extra_calls_for_train.toLocaleString('en-US'), r.extra_tokens_for_train.toLocaleString('en-US'), tpf == null ? 'NA' : tpf.toLocaleString('en-US')]);
  }
}
const vbTable = valBucketRows.filter((r) => r.scope === 'ALL').map((r) => [
  r.bucket, r.n_texts, fmt(r.pct), fmt(r.accuracy), fmt(r.macro_f1), fmt(r.mean_entropy), r.high_conf_error_count
]);
const ebTable = e4BucketRows.filter((r) => r.scope === 'ALL').map((r) => [
  r.bucket, r.n_texts, fmt(r.pct), fmt(r.accuracy_vs_true), fmt(r.macro_f1_vs_true), fmt(r.mean_entropy), r.high_conf_error_count
]);
const e4SummaryTable = [...ENABLED, 'ALL'].map((s) => {
  const x = e4Overall[s];
  return [s, x.n_texts, fmt(x.accuracy_vs_true), fmt(x.macro_f1_vs_true), fmt(x.full_agree_frac), fmt(x.mean_majority_frac), x.strong_disagreement_count];
});
const ordTable = orderingSummary.map((r) => [
  r.analysis_set, r.scope, r.n_groups, r.n_pairs, fmt(r.pair_ordering_accuracy), fmt(r.non_tie_accuracy),
  fmt(r.tie_rate), fmt(r.mean_correct_pairs_per_group), fmt(r.groups_all_pairs_correct_rate), fmt(r.mean_gap)
]);
const m10 = stat('ALL', 10), m8 = stat('ALL', 8), m6 = stat('ALL', 6);
const cb810 = costRows.find((x) => x.scope === 'ALL' && x.m_from === 8 && x.m_to === 10);
const e4All = e4Overall.ALL;
const ordAll = orderingSummary.find((x) => x.analysis_set === 'E4_train_5LGT_per_group' && x.scope === 'ALL');

const report = [
  '# P6-E6 稳定性、采样次数、置信度与组内排序分析',
  '',
  '> 本报告只复用 E3 验证缓存、E4 聚合结果与既有验证预测；**不调用 API、不使用留出集、不接触测试集**。E0–E5 的既有结论不变。',
  '',
  '## 1. 结论摘要',
  '',
  `- 采样次数：E3 平衡验证集上，macro-F1 从 m=6 的 ${fmt(m6.macro_f1)} 到 m=8 的 ${fmt(m8.macro_f1)}、m=10 的 ${fmt(m10.macro_f1)}；Brier 从 ${fmt(m8.brier)} 降到 ${fmt(m10.brier)}。8 次已可用，但 8→10 在整体上仍有 ${fmt(cb810.delta_macro_f1)} 的 macro-F1 增量，代价约 ${cb810.extra_tokens_for_train.toLocaleString('en-US')} tokens（E4 全量 12,600 篇口径）。`,
  '- E4 已实际按 k=10 完成 126,000 次调用，因此本报告不改变既有软标签；E6 结果用于解释 k=10 的价值、论文报告和未来 KD-X/重跑的依据。',
  `- 置信度与正确率：E3 验证中全票一致（10/10）的文本 macro-F1 为 ${fmt(valBucketRows.find((r) => r.scope === 'ALL' && r.bucket === 'unanimous_10of10')?.macro_f1)}，平票（5:5）组为 ${fmt(valBucketRows.find((r) => r.scope === 'ALL' && r.bucket === 'tie_5of10')?.macro_f1)}；建议 P5 对低一致样本在**验证集**上试降权/筛选，而非丢弃全部。`,
  `- 训练集软标签（E4，自然 1:5 先验）与真实标签一致率 ${fmt(e4All.accuracy_vs_true)}、macro-F1 ${fmt(e4All.macro_f1_vs_true)}；强反对（多数比例≥0.8 但判错）${e4All.strong_disagreement_count} 篇，占 ${fmt(e4All.strong_disagreement_count / e4All.n_texts)}。`,
  `- 同组 HWT/LGT 排序（E4 训练，5 个 LGT/组）：共 ${ordAll.n_pairs.toLocaleString('en-US')} 对，pair 级排序正确率 ${fmt(ordAll.pair_ordering_accuracy)}，平票率 ${fmt(ordAll.tie_rate)}，完整 5 对全对组比例 ${fmt(ordAll.groups_all_pairs_correct_rate)}。该文件可作为 P5 的组内排序（pairwise/rank）辅助信号，但只能作为训练集上的探索性信号。`,
  '',
  '## 2. 数据与口径',
  '',
  '- 验证集来源：E3 缓存，1,200 条 = 每语言 300 条（150 HWT + 150 LGT），语言为 Ancient Greek、Arabic、Classical Chinese、Latin；其余集合未使用。',
  '- 训练集来源：`p6/teacher_soft_labels.csv`（E4，仅 3 个 `soft_label_enabled` 语言，共 12,600 篇；每篇 10 次有效调用，`teacher_status=ok`）。Arabic 为 Tier C，不进入本报告的 E4 统计。',
  '- 采样前缀稳定性与 `analyze_e3.mjs` 一致：只取 `sample_idx < m` 的调用；主聚合仍以全部 10 次为准。',
  '- 未使用 holdout、未使用测试集；未产生新的教师调用；E5 属性全部门控失败（`attribute_enabled=false`），本报告不做属性相关结论。',
  '',
  '## 3. 采样次数曲线（E3 平衡验证集）',
  '',
  mdTable(['语言', 'm', 'macro-F1', 'Brier', 'ECE', '平均多数比例', '全票一致'], stTable),
  '',
  '- 完整 m=1..10 及 accuracy/balanced accuracy/entropy 见 `p6/analysis/e6_stability_by_m.csv`。',
  '- 平票率与原始 E3 报告一致（10 次采样中间值），不单独作为否决项。',
  '',
  '## 4. 额外采样的成本-收益（用于 k 选择 / 论文）',
  '',
  mdTable(['范围', 'm 变化', 'Δmacro-F1', 'ΔBrier', '新增调用', '新增 tokens（全训练集口径）', 'tokens / +0.01 macro-F1'], cbTable),
  '',
  `- 上表“新增 tokens”按 E4 合格语言训练文本量估算（${trainTextsAll.toLocaleString('en-US')} 篇：Greek/Chinese/Latin 各 ${trainTextsByLang['Ancient Greek']}/ ${trainTextsByLang['Classical Chinese']} / ${trainTextsByLang['Latin']}），单次 token 采用 E3 各语言实测 ` + '`accounted_tokens` 均值；不含 prompt 之外的额外重试。',
  '- E4 已实际消耗 63,250,790 tokens（k=10），低于 120M 阶段上限；因此成本-收益表是**解释性**证据，不是追加调用的授权。',
  '- 所有 m 变化完整表见 `p6/analysis/sampling_cost_benefit.csv`；若未来做 KD-X 或重跑，k 的选择仍应基于验证集并预先登记，不能看测试集决定。',
  '',
  '## 5. 置信度/一致性与正确率',
  '',
  '### 5.1 E3 验证集（平衡，按多数比例分桶）',
  '',
  mdTable(['一致度桶', '文本数', '占比', 'accuracy', 'macro-F1', '平均熵', '高置信错误数'], vbTable),
  '',
  '- 桶定义：`unanimous_10of10`（10/10）、`high_8to9of10`（8–9/10）、`medium_6to7of10`（6–7/10）、`tie_5of10`（5:5）。',
  '- 逐语言结果见 `p6/analysis/validation_uncertainty_buckets.csv`。该分桶在 E3 前未用于门控，仅为 E6 描述性分析。',
  '',
  '### 5.2 E4 训练集（自然先验，按多数比例分桶）',
  '',
  mdTable(['一致度桶', '文本数', '占比', '与真实标签一致率', 'macro-F1 vs 真实', '平均熵', '高置信错误数'], ebTable),
  '',
  '- 训练集保持 1:5 HWT:LGT 自然先验；这里的一致率/macro-F1 **仅为描述性检查**，不能与 E3 平衡验证直接比较，也不能替代 P2 独立评测。',
  '- 逐语言结果见 `p6/analysis/e4_uncertainty_buckets.csv`。',
  '',
  '## 6. 训练集软标签 vs 真实标签（E4 汇总）',
  '',
  mdTable(['范围', '文本数', '与真实一致率', 'macro-F1 vs 真实', '全票一致', '平均多数比例', '强反对数'], e4SummaryTable),
  '',
  '- 软标签字段、平滑公式与 P5 使用方式仍以 `p6/teacher_e4_quality_report.md` 为准；E6 不修改任何标签。',
  '- “强反对”示例与逐篇明细可从 `teacher_soft_labels.csv` 的 `majority_frac`、`teacher_status`、`y_true` 重建。',
  '',
  '## 7. 同组 HWT/LGT 组内排序',
  '',
  mdTable(['数据集', '范围', '组数', '对数', '排序正确率', '非平票正确率', '平票率', '组均正确对数', '全对组比例', '平均 gap'], ordTable),
  '',
  '- `gap = p_ai_lgt − p_ai_hwt`，`ordering_correct = gap > 0`，`tie = gap == 0`；字段与完整数据见 `p6/teacher_group_pairs.csv`（10,500 对，E4 训练集）。',
  '- E3 验证集每组只有 1 个 LGT（由 E3 抽样设计决定），故其 `max_pairs_per_group=1`，结果仅作对照。',
  '- 组内排序是一个**探索性排序信号**（可供 P5 做 L_rank 消融），不是官方评测指标；同一组 5 个 LGT 共享一个 HWT，P5 使用时必须保持按 `group_id` 分组，避免泄漏/重复计数。',
  '',
  '## 8. 给 P5 的使用建议',
  '',
  '1. 主训练继续使用 `teacher_soft_labels.csv` 的 3 个 `soft_label_enabled` 语言；Arabic 保持 B0 fallback，不得补造教师标签。',
  '2. `teacher_status=ok` 的 12,600 篇均可使用；建议在 P5 自己的验证集上比较“全部使用 / 对 majority_frac≤0.6 或高熵样本降权 / 只用全票一致+高一致”三档，本报告不替 P5 决定损失权重。',
  '3. `teacher_group_pairs.csv` 可用于组内 pairwise hinge（`L_rank`）消融；只允许在训练集上构造，超参与是否启用必须在验证集上选择。',
  '4. `attribute_enabled=false`（全部语言）；`teacher_attributes.csv` 仅覆盖 900 篇子集，不能作为主训练属性监督或全量属性标签。',
  '5. 所有教师输出、缓存与日志只能用于训练/验证口径；不得用测试集调参或选阈值。',
  '',
  '## 9. 产物',
  '',
  '- `p6/analysis/stability.md`（本报告）',
  '- `p6/teacher_group_pairs.csv`（10,500 行 + header）',
  '- `p6/analysis/e6_stability_by_m.csv`、`p6/analysis/validation_uncertainty_buckets.csv`、`p6/analysis/e4_uncertainty_buckets.csv`、`p6/analysis/group_ordering_summary.csv`、`p6/analysis/sampling_cost_benefit.csv`',
  '- `p6/analysis/e6_full.json`（全部数值与口径）',
  '- 复现命令：在仓库根目录运行 `node p6/scripts/analyze_e6.mjs`（无 API 调用）',
  ''
].join('\n');
fs.writeFileSync(path.join(P6, 'analysis', 'stability.md'), report);

console.log(JSON.stringify({
  outputs: {
    report: 'p6/analysis/stability.md',
    group_pairs: 'p6/teacher_group_pairs.csv',
    stability_by_m: 'p6/analysis/e6_stability_by_m.csv',
    group_ordering_summary: 'p6/analysis/group_ordering_summary.csv',
    full: 'p6/analysis/e6_full.json'
  },
  stability_key: { m6: { f1: m6.macro_f1, brier: m6.brier }, m8: { f1: m8.macro_f1, brier: m8.brier }, m10: { f1: m10.macro_f1, brier: m10.brier } },
  group_pairs_e4: ordAll,
  e4_overall: e4All
}, null, 2));
