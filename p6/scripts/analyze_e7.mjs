import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { P6, ensureDirs } from './lib.mjs';
import {
  binaryMetrics, mean, quantile, round, toCsv
} from './metrics.mjs';

ensureDirs();

const LANGS = ['Ancient Greek', 'Arabic', 'Classical Chinese', 'Latin'];
const LENGTH_BUCKETS = ['<=250', '251-500', '501-1000', '>1000'];
const Q_BUCKETS = ['Q1_low', 'Q2', 'Q3', 'Q4_high'];
const AGREE_BUCKETS = ['unanimous_10of10', 'high_8to9of10', 'medium_6to7of10', 'tie_5of10'];
const ERROR_TYPES = ['FP_human_as_AI', 'FN_AI_as_human'];

function parseCsvLine(line) {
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

// ============================================================
// 0. Scope / gate metadata
// ============================================================
const gate = JSON.parse(fs.readFileSync(path.join(P6, 'teacher_gate.json'), 'utf8'));
const enabledLangs = gate.summary.soft_label_enabled_languages || [];
const disabledLangs = gate.summary.soft_label_disabled_languages || [];
const enabledSet = new Set(enabledLangs);
const disabledSet = new Set(disabledLangs);
for (const lang of LANGS) {
  if (!enabledSet.has(lang) && !disabledSet.has(lang)) throw new Error(`language not in gate: ${lang}`);
}
if ([...enabledLangs, ...disabledLangs].some((l) => !LANGS.includes(l))) throw new Error('gate has unknown language');

// ============================================================
// 1. Text features and train-distribution quartiles
// ============================================================
// Tokenization is defined per language and frozen for this report:
// - Greek / Arabic / Latin: lowercased runs of Unicode letters/digits/combining marks (word-level)
// - Classical Chinese: individual Han characters (no word segmentation available)
function tokenize(text, language) {
  const s = String(text).normalize('NFC').toLowerCase();
  if (language === 'Classical Chinese') return s.match(/\p{Script=Han}/gu) ?? [];
  return s.match(/[\p{L}\p{M}\p{N}]+/gu) ?? [];
}

function textFeatures(text, language) {
  const toks = tokenize(text, language);
  const n = toks.length;
  const ttr = n ? new Set(toks).size / n : null;
  let triTotal = 0, triRep = 0;
  const seen = new Set();
  for (let i = 0; i + 2 < n; i++) {
    const key = `${toks[i]}\u0001${toks[i + 1]}\u0001${toks[i + 2]}`;
    triTotal++;
    if (!seen.has(key)) seen.add(key);
    else triRep++;
  }
  const rep3 = triTotal ? triRep / triTotal : null;
  return { n_tokens: n, ttr, rep3, tri_total: triTotal, tri_repeated: triRep };
}

function lengthBucket(n) {
  if (n <= 250) return '<=250';
  if (n <= 500) return '251-500';
  if (n <= 1000) return '501-1000';
  return '>1000';
}
function agreementBucket(a) {
  if (a >= 1 - 1e-9) return 'unanimous_10of10';
  if (a >= 0.8 - 1e-9) return 'high_8to9of10';
  if (a >= 0.6 - 1e-9) return 'medium_6to7of10';
  if (Math.abs(a - 0.5) < 1e-9) return 'tie_5of10';
  return 'other';
}
function quartileBucket(v, q) {
  if (v == null || !Number.isFinite(v)) return 'NA';
  if (v <= q[0]) return 'Q1_low';
  if (v <= q[1]) return 'Q2';
  if (v <= q[2]) return 'Q3';
  return 'Q4_high';
}

// Read texts.jsonl line by line. Only train (for quartile thresholds) and val
// (joined to E3) are retained; holdout rows are discarded and never analyzed.
const valById = new Map();
const trainFeat = new Map(LANGS.map((l) => [l, []]));
const nTextLines = { train: 0, val: 0, holdout_ignored: 0 };
const textPath = path.join(P6, 'data', 'texts.jsonl');
const rl = readline.createInterface({ input: fs.createReadStream(textPath, 'utf8'), crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  const t = JSON.parse(line);
  if (t.split === 'train') {
    if (!trainFeat.has(t.language)) throw new Error(`unknown train language: ${t.language}`);
    trainFeat.get(t.language).push(textFeatures(t.text, t.language));
    nTextLines.train++;
  } else if (t.split === 'val') {
    valById.set(t.text_id, t);
    nTextLines.val++;
  } else if (t.split === 'holdout') {
    nTextLines.holdout_ignored++;
  } else {
    throw new Error(`unexpected split in texts.jsonl: ${t.split} (test must never be read/used)`);
  }
}
if (nTextLines.train !== 16800) throw new Error(`train texts=${nTextLines.train}, expected 16800`);
if (nTextLines.val !== 3600) throw new Error(`val texts=${nTextLines.val}, expected 3600`);

const thresholds = {};
for (const lang of LANGS) {
  const feats = trainFeat.get(lang);
  if (!feats.length) throw new Error(`no train texts for ${lang}`);
  const ttrs = feats.map((f) => f.ttr).filter((v) => v != null);
  const reps = feats.map((f) => f.rep3).filter((v) => v != null);
  if (!ttrs.length || !reps.length) throw new Error(`missing features for ${lang}`);
  const makeQ = (arr) => {
    const q1 = quantile(arr, 0.25), q2 = quantile(arr, 0.50), q3 = quantile(arr, 0.75);
    return {
      n: arr.length,
      q1: round(q1, 6),
      q2: round(q2, 6),
      q3: round(q3, 6),
      raw: [q1, q2, q3],
      mean: round(mean(arr), 6)
    };
  };
  thresholds[lang] = {
    n_train_texts: feats.length,
    ttr: makeQ(ttrs),
    rep3: makeQ(reps)
  };
}

// ============================================================
// 2. Join E3 validation predictions + features
// ============================================================
const valCsv = readCsv(path.join(P6, 'teacher_val_predictions.csv'));
if (valCsv.rows.length !== 1200) throw new Error(`E3 val predictions=${valCsv.rows.length}, expected 1200`);
const rows = [];
for (const r of valCsv.rows) {
  const t = valById.get(r.text_id);
  if (!t) throw new Error(`E3 text not found in val split: ${r.text_id}`);
  if (t.split !== 'val') throw new Error(`E3 text split is not val: ${r.text_id}`);
  if (t.language !== r.language) throw new Error(`language mismatch for ${r.text_id}`);
  if (Number(t.y_true) !== Number(r.y_true)) throw new Error(`y_true mismatch for ${r.text_id}`);
  if ((t.side === 'HWT' && Number(t.y_true) !== 0) || (t.side === 'LGT' && Number(t.y_true) !== 1)) {
    throw new Error(`side/y_true mismatch in texts.jsonl for ${r.text_id}`);
  }
  const f = textFeatures(t.text, t.language);
  const q = thresholds[r.language];
  const nChars = Number(t.n_chars);
  const agree = Number(r.agreement);
  const yTrue = Number(r.y_true);
  const pred = Number(r.majority_label);
  if (![0, 1].includes(yTrue) || ![0, 1].includes(pred)) throw new Error(`bad label for ${r.text_id}`);
  rows.push({
    text_id: r.text_id,
    language: r.language,
    group_id: r.group_id,
    side: t.side,
    y_true: yTrue,
    pred,
    p_ai: Number(r.p_ai),
    agreement: agree,
    n_valid: Number(r.n_valid),
    entropy: Number(r.entropy),
    n_chars: nChars,
    n_tokens: f.n_tokens,
    ttr: f.ttr,
    rep3: f.rep3,
    length_bucket: lengthBucket(nChars),
    ttr_quartile: quartileBucket(f.ttr, q.ttr.raw),
    rep3_quartile: quartileBucket(f.rep3, q.rep3.raw),
    agreement_bucket: agreementBucket(agree),
    error: pred !== yTrue,
    text: t.text
  });
}
const e3Ids = new Set(valCsv.rows.map((r) => r.text_id));
if (e3Ids.size !== 1200) throw new Error('duplicate text_id in E3 predictions');
if (rows.some((r) => r.language === 'Arabic' && !disabledSet.has('Arabic'))) throw new Error('Arabic gate mismatch');
if (rows.some((r) => !r.language)) throw new Error('missing language');

// Check that val texts not in E3 were not used anywhere; every metric below
// only sees `rows`.
const nErrors = rows.filter((r) => r.error).length;
if (nErrors !== 168) throw new Error(`teacher errors=${nErrors}, expected 168`);

// ============================================================
// 3. Slices
// ============================================================
function sliceMetrics(subset) {
  const n = subset.length;
  const base = {
    n_texts: n, n_hwt: 0, n_lgt: 0,
    accuracy: null, macro_f1: null, balanced_accuracy: null,
    recall_0: null, recall_1: null, precision_0: null, precision_1: null,
    error_rate: null, error_count: null, brier: null,
    mean_p_ai: null, mean_agreement: null, mean_entropy: null
  };
  if (!n) return base;
  const y = subset.map((r) => r.y_true);
  const p = subset.map((r) => r.pred);
  const probs = subset.map((r) => r.p_ai);
  const mm = binaryMetrics(y, p);
  const n0 = y.filter((v) => v === 0).length;
  const n1 = y.filter((v) => v === 1).length;
  const has0 = n0 > 0, has1 = n1 > 0;
  const errors = n - (mm.tp + mm.tn);
  return {
    n_texts: n,
    n_hwt: n0,
    n_lgt: n1,
    accuracy: mm.accuracy,
    macro_f1: has0 && has1 ? mm.macro_f1 : null,
    balanced_accuracy: has0 && has1 ? mm.balanced_accuracy : null,
    recall_0: has0 ? mm.recall_0 : null,
    recall_1: has1 ? mm.recall_1 : null,
    precision_0: has0 ? mm.precision_0 : null,
    precision_1: has1 ? mm.precision_1 : null,
    error_rate: round(errors / n),
    error_count: errors,
    brier: round(mean(subset.map((r) => (r.p_ai - r.y_true) ** 2))),
    mean_p_ai: round(mean(probs)),
    mean_agreement: round(mean(subset.map((r) => r.agreement))),
    mean_entropy: round(mean(subset.map((r) => r.entropy)))
  };
}

const sliceRows = [];
function pushSlice(dimension, slice, subset) {
  if (!subset.length) return;
  sliceRows.push({ dimension, slice, ...sliceMetrics(subset) });
}
pushSlice('overall', 'ALL', rows);
for (const lang of LANGS) pushSlice('language', lang, rows.filter((r) => r.language === lang));
for (const b of LENGTH_BUCKETS) pushSlice('length_bucket', b, rows.filter((r) => r.length_bucket === b));
for (const b of Q_BUCKETS) pushSlice('ttr_quartile', b, rows.filter((r) => r.ttr_quartile === b));
for (const b of Q_BUCKETS) pushSlice('rep3_quartile', b, rows.filter((r) => r.rep3_quartile === b));
for (const b of ['HWT', 'LGT']) pushSlice('side', b, rows.filter((r) => r.side === b));
for (const b of AGREE_BUCKETS) pushSlice('agreement_bucket', b, rows.filter((r) => r.agreement_bucket === b));
pushSlice('gate_status', 'soft_label_enabled', rows.filter((r) => enabledSet.has(r.language)));
pushSlice('gate_status', 'soft_label_disabled', rows.filter((r) => disabledSet.has(r.language)));
for (const lang of LANGS) {
  const sub = rows.filter((r) => r.language === lang);
  for (const b of LENGTH_BUCKETS) pushSlice('language_x_length_bucket', `${lang}|${b}`, sub.filter((r) => r.length_bucket === b));
  for (const b of Q_BUCKETS) pushSlice('language_x_ttr_quartile', `${lang}|${b}`, sub.filter((r) => r.ttr_quartile === b));
  for (const b of Q_BUCKETS) pushSlice('language_x_rep3_quartile', `${lang}|${b}`, sub.filter((r) => r.rep3_quartile === b));
  for (const b of AGREE_BUCKETS) pushSlice('language_x_agreement_bucket', `${lang}|${b}`, sub.filter((r) => r.agreement_bucket === b));
}
// Any bucket outside the predefined labels should never happen.
if (rows.some((r) => r.ttr_quartile === 'NA' || r.rep3_quartile === 'NA' || r.agreement_bucket === 'other')) {
  throw new Error('unexpected NA/other bucket in E7 features');
}

const sliceCols = [
  'dimension', 'slice', 'n_texts', 'n_hwt', 'n_lgt', 'accuracy', 'macro_f1',
  'balanced_accuracy', 'recall_0', 'recall_1', 'precision_0', 'precision_1',
  'error_rate', 'error_count', 'brier', 'mean_p_ai', 'mean_agreement', 'mean_entropy'
];
fs.writeFileSync(path.join(P6, 'analysis', 'ood_slices.csv'), toCsv(sliceRows, sliceCols));

// ============================================================
// 4. Error cases (all 168; heuristic tags only)
// ============================================================
function heuristicTags(e) {
  const tags = [];
  if (e.n_chars <= 250) tags.push('short_text');
  if (e.n_chars > 1000) tags.push('long_text');
  if (e.ttr_quartile === 'Q1_low') tags.push('low_ttr');
  if (e.ttr_quartile === 'Q4_high') tags.push('high_ttr');
  if (e.rep3_quartile === 'Q1_low') tags.push('low_rep3');
  if (e.rep3_quartile === 'Q4_high') tags.push('high_rep3');
  if (e.agreement >= 0.8) tags.push('high_conf_error');
  if (e.agreement >= 1 - 1e-9) tags.push('unanimous_but_wrong');
  if (e.agreement < 0.8) tags.push('low_agreement');
  if (Math.abs(e.agreement - 0.5) < 1e-9) tags.push('tie_predicted_AI');
  return tags.length ? tags.join(';') : 'none';
}
function excerpt(text, max = 80) {
  const s = String(text).replace(/\s+/g, ' ').trim();
  const chars = Array.from(s);
  return chars.length > max ? chars.slice(0, max).join('') + '…' : s;
}

const errors = rows.filter((r) => r.error).map((r) => ({
  language: r.language,
  text_id: r.text_id,
  group_id: r.group_id,
  side: r.side,
  y_true: r.y_true,
  majority_label: r.pred,
  p_ai: r.p_ai,
  agreement: r.agreement,
  n_valid: r.n_valid,
  entropy: r.entropy,
  error_type: r.y_true === 0 ? 'FP_human_as_AI' : 'FN_AI_as_human',
  high_confidence: r.agreement >= 0.8,
  n_chars: r.n_chars,
  n_tokens: r.n_tokens,
  length_bucket: r.length_bucket,
  ttr: round(r.ttr, 6),
  ttr_quartile: r.ttr_quartile,
  rep3: round(r.rep3, 6),
  rep3_quartile: r.rep3_quartile,
  agreement_bucket: r.agreement_bucket,
  heuristic_tags: heuristicTags(r),
  manual_category: '',
  text_excerpt: excerpt(r.text)
}));
const langIdx = new Map(LANGS.map((l, i) => [l, i]));
const typeIdx = new Map(ERROR_TYPES.map((t, i) => [t, i]));
errors.sort((a, b) => {
  const la = langIdx.get(a.language) - langIdx.get(b.language);
  if (la) return la;
  const ta = typeIdx.get(a.error_type) - typeIdx.get(b.error_type);
  if (ta) return ta;
  // Show most confident mistakes first: FP high p_ai, FN low p_ai.
  const ca = a.error_type === 'FP_human_as_AI' ? -a.p_ai : a.p_ai;
  const cb = b.error_type === 'FP_human_as_AI' ? -b.p_ai : b.p_ai;
  if (ca !== cb) return ca - cb;
  return a.text_id < b.text_id ? -1 : a.text_id > b.text_id ? 1 : 0;
});
const errorCols = [
  'language', 'text_id', 'group_id', 'side', 'y_true', 'majority_label', 'p_ai',
  'agreement', 'n_valid', 'entropy', 'error_type', 'high_confidence',
  'n_chars', 'n_tokens', 'length_bucket', 'ttr', 'ttr_quartile', 'rep3',
  'rep3_quartile', 'agreement_bucket', 'heuristic_tags', 'manual_category', 'text_excerpt'
];
fs.writeFileSync(path.join(P6, 'analysis', 'error_cases.csv'), toCsv(errors, errorCols));

const errorSummary = { total: errors.length, by_language: {} };
for (const lang of LANGS) {
  const es = errors.filter((e) => e.language === lang);
  const langRows = rows.filter((r) => r.language === lang);
  errorSummary.by_language[lang] = {
    n_texts: langRows.length,
    n_errors: es.length,
    error_rate: round(es.length / langRows.length),
    FP_human_as_AI: es.filter((e) => e.error_type === 'FP_human_as_AI').length,
    FN_AI_as_human: es.filter((e) => e.error_type === 'FN_AI_as_human').length,
    high_confidence_errors: es.filter((e) => e.high_confidence).length,
    unanimous_errors: es.filter((e) => e.agreement >= 1 - 1e-9).length
  };
}
errorSummary.FP_human_as_AI = errors.filter((e) => e.error_type === 'FP_human_as_AI').length;
errorSummary.FN_AI_as_human = errors.filter((e) => e.error_type === 'FN_AI_as_human').length;
errorSummary.high_confidence_errors = errors.filter((e) => e.high_confidence).length;
errorSummary.unanimous_errors = errors.filter((e) => e.agreement >= 1 - 1e-9).length;

// ============================================================
// 5. B0 complementarity is blocked (missing P3/P4 artifacts)
// ============================================================
const pendingB0 = {
  status: 'blocked_missing_B0_inputs',
  generated_by: 'p6/scripts/analyze_e7.mjs',
  target_dataset: 'E3_teacher_val (1,200 val texts; 4 languages x 300; no holdout, no test)',
  blocked_output: 'p6/analysis/teacher_b0_complementarity.csv',
  not_created_reason: 'P6 workspace has no B0 validation predictions and no B0 vocab.json/tokenizer artifacts (root contains only data/, p6/, planning docs and try_api.py). Fabricating rows would be invalid.',
  required_inputs: [
    {
      artifact: 'B0 validation predictions (P3/P4 model, frozen before test)',
      workspace_found: false,
      required_fields: ['text_id', 'language', 'split', 'y_true', 'pred_b0 (0/1)', 'p_ai_b0 or score (optional for Spearman)'],
      constraints: 'split must be val for exactly the same 1,200 E3 text_ids; no holdout/test rows'
    },
    {
      artifact: 'B0 vocab.json (P3/P4 tokenizer vocabulary)',
      workspace_found: false,
      required_fields: ['token/id mapping or vocab size'],
      constraints: 'used only to compute UNK ratio buckets on the same E3 val texts; thresholds frozen from train distribution'
    }
  ],
  planned_metrics_if_unblocked: [
    'error overlap 4-way table: both_correct, teacher_wrong_b0_right, teacher_right_b0_wrong, both_wrong',
    'per-slice macro-F1 / recall_0 / recall_1 / error rate for teacher and B0 (same slices as ood_slices.csv)',
    'Spearman correlation between teacher p_ai and B0 score/probability on val',
    'conditional accuracy: P(teacher correct | B0 wrong), P(B0 correct | teacher wrong), marginal gain placeholder (no fusion fitted)',
    'UNK-ratio slices: 0, 0-5%, 5-10%, >10%'
  ],
  planned_output_columns: [
    'text_id', 'language', 'group_id', 'y_true', 'teacher_pred', 'teacher_p_ai',
    'b0_pred', 'b0_p_ai', 'teacher_correct', 'b0_correct', 'overlap_category'
  ],
  planned_overlap_categories: [
    'both_correct', 'teacher_wrong_b0_right', 'teacher_right_b0_wrong', 'both_wrong'
  ],
  manual_annotation_categories: [
    'short_text', 'proper_noun', 'modern_word', 'high_UNK', 'style_imitation', 'suspected_label_noise'
  ],
  manual_annotation_note: 'error_cases.csv only contains objective heuristic_tags (length, TTR/rep3 quartiles, agreement). Semantic categories (proper_noun, modern_word, style_imitation, suspected_label_noise) require manual review; manual_category is intentionally left blank and not auto-labeled.',
  unblocked_action: 'Provide the B0 val predictions and vocab.json (or explicit paths); compute locally with no API calls; do not touch holdout/test; then add the complementarity CSV and update ood_error_analysis.md.'
};
fs.writeFileSync(path.join(P6, 'analysis', 'e7_pending_b0.json'), JSON.stringify(pendingB0, null, 2) + '\n');

// ============================================================
// 6. Markdown report
// ============================================================
const bySlice = new Map(sliceRows.map((r) => [`${r.dimension}|${r.slice}`, r]));
const getSlice = (dim, sl) => bySlice.get(`${dim}|${sl}`);
const f4 = (x) => (x == null || !Number.isFinite(x) ? 'NA' : Number(x).toFixed(4));
const f2 = (x) => (x == null || !Number.isFinite(x) ? 'NA' : Number(x).toFixed(2));
const pct = (x) => (x == null || !Number.isFinite(x) ? 'NA' : (100 * x).toFixed(2) + '%');
function esc(x) { return String(x ?? '').replaceAll('|', '\\|').replace(/\s+/g, ' '); }
function mdTable(headers, body) {
  const lines = [`| ${headers.map(esc).join(' | ')} |`, `| ${headers.map(() => '---').join(' | ')} |`];
  for (const r of body) lines.push(`| ${r.map(esc).join(' | ')} |`);
  return lines.join('\n');
}

const overall = getSlice('overall', 'ALL');
const langSlices = LANGS.map((l) => ({ lang: l, ...getSlice('language', l) }));
const enabledSlice = getSlice('gate_status', 'soft_label_enabled');
const disabledSlice = getSlice('gate_status', 'soft_label_disabled');
const bestLang = [...langSlices].filter((r) => r.macro_f1 != null).sort((a, b) => b.macro_f1 - a.macro_f1)[0];
const worstLang = [...langSlices].filter((r) => r.macro_f1 != null).sort((a, b) => a.macro_f1 - b.macro_f1)[0];

const lenRows = LENGTH_BUCKETS.map((b) => ({ bucket: b, ...getSlice('length_bucket', b) }));
const ttrRows = Q_BUCKETS.map((b) => ({ bucket: b, ...getSlice('ttr_quartile', b) }));
const repRows = Q_BUCKETS.map((b) => ({ bucket: b, ...getSlice('rep3_quartile', b) }));
const sideRows = ['HWT', 'LGT'].map((b) => ({ bucket: b, ...getSlice('side', b) }));
const agreeRows = AGREE_BUCKETS.map((b) => ({ bucket: b, ...getSlice('agreement_bucket', b) }));

const examples = [];
for (const lang of LANGS) {
  for (const et of ERROR_TYPES) {
    const es = errors.filter((e) => e.language === lang && e.error_type === et);
    // errors are already ordered least-confident last; take the most confident 2.
    for (const e of es.slice(0, 2)) examples.push(e);
  }
}

const crossLanguages = [];
for (const lang of LANGS) {
  crossLanguages.push({
    lang,
    length: LENGTH_BUCKETS.map((b) => ({ bucket: b, ...getSlice('language_x_length_bucket', `${lang}|${b}`) })).filter((r) => r.n_texts > 0),
    ttr: Q_BUCKETS.map((b) => ({ bucket: b, ...getSlice('language_x_ttr_quartile', `${lang}|${b}`) })).filter((r) => r.n_texts > 0),
    rep3: Q_BUCKETS.map((b) => ({ bucket: b, ...getSlice('language_x_rep3_quartile', `${lang}|${b}`) })).filter((r) => r.n_texts > 0),
    agreement: AGREE_BUCKETS.map((b) => ({ bucket: b, ...getSlice('language_x_agreement_bucket', `${lang}|${b}`) })).filter((r) => r.n_texts > 0)
  });
}

const tieAllLgt = rows.filter((r) => r.agreement_bucket === 'tie_5of10').every((r) => r.y_true === 1);
const tieCount = rows.filter((r) => r.agreement_bucket === 'tie_5of10').length;
const overallRec0 = overall.recall_0;
const overallRec1 = overall.recall_1;
const byBucket = (arr, b) => arr.find((r) => r.bucket === b) || { n_texts: 0, macro_f1: null };
const shortSlice = byBucket(lenRows, '<=250');
const midLenSlice = byBucket(lenRows, '251-500');
const longSlice = byBucket(lenRows, '>1000');
const ttrLow = byBucket(ttrRows, 'Q1_low');
const ttrHigh = byBucket(ttrRows, 'Q4_high');
const repLow = byBucket(repRows, 'Q1_low');
const repHigh = byBucket(repRows, 'Q4_high');

const report = [];
report.push('# P6-E7 OOD、错误分析与 B0 互补性（教师侧）');
report.push('');
report.push('> 本报告只复用 E3 验证集教师预测、`p6/data/texts.jsonl` 中已冻结的文本与训练集分布统计；**不调用 API、不使用 holdout、不接触测试集**。E3/E5 的门控结论不变。');
report.push('');
report.push('## 1. 结论摘要');
report.push('');
report.push(`- 数据边界：E3 平衡验证集 ${overall.n_texts} 篇（4 语言 × 300；每语言 150 HWT + 150 LGT）。教师整体 accuracy=${f4(overall.accuracy)}、macro-F1=${f4(overall.macro_f1)}、Brier=${f4(overall.brier)}、错误 ${overall.error_count} 篇（错误率 ${pct(overall.error_rate)}）。人类类召回=${f4(overallRec0)}、AI 类召回=${f4(overallRec1)}。`);
report.push(`- 语言：soft-label 启用的 3 个语言（${enabledLangs.join('、')}）macro-F1=${f4(enabledSlice.macro_f1)}；被禁用的 Arabic（Tier C）macro-F1=${f4(disabledSlice.macro_f1)}。最强语言 ${bestLang.lang}（macro-F1=${f4(bestLang.macro_f1)}），最弱 ${worstLang.lang}（macro-F1=${f4(worstLang.macro_f1)}）。Arabic 仅保留 B0 fallback，本报告不改变该决定。`);
report.push(`- 错误构成：共 ${errorSummary.total} 篇错误，其中 FP（人类判成 AI）${errorSummary.FP_human_as_AI} 篇、FN（AI 判成人类）${errorSummary.FN_AI_as_human} 篇；高一致（agreement≥0.8）错误 ${errorSummary.high_confidence_errors} 篇，全票一致（10/10）却判错 ${errorSummary.unanimous_errors} 篇。逐语言案例见 \`p6/analysis/error_cases.csv\`（全部 168 篇，不抽样）。`);
report.push(`- 长度/TTR/重复度：长度 <=250 桶仅 ${shortSlice.n_texts} 篇且全为 LGT（macro-F1 NA），251-500 桶 macro-F1=${f4(midLenSlice.macro_f1)}、>1000 桶=${f4(longSlice.macro_f1)}；TTR Q1_low=${f4(ttrLow.macro_f1)} vs Q4_high=${f4(ttrHigh.macro_f1)}；rep3 Q1_low=${f4(repLow.macro_f1)} vs Q4_high=${f4(repHigh.macro_f1)}。但各桶类别/语言构成不均、rep3 分位阈值退化（Q1_low=${repLow.n_texts} 篇，非等频四分位）且未做显著性检验；这些切片是训练分布定义的内部 OOD 代理，不能当作官方 OOD 测试，也不能用于测试集调参。`);
report.push(`- 置信度：全票一致桶 macro-F1=${f4(getSlice('agreement_bucket', 'unanimous_10of10').macro_f1)}；6–7/10 桶 macro-F1=${f4(getSlice('agreement_bucket', 'medium_6to7of10').macro_f1)}；平票桶 ${tieCount} 篇${tieAllLgt ? '且全部 y_true=1（LGT）' : ''}，macro-F1 不可定义。低一致样本仍有可用概率信号，建议 P5 在验证集上试降权而非直接丢弃。`);
report.push('- **B0 互补性与 UNK 比例切片：blocked**。当前工作区没有 B0 验证预测与 B0 `vocab.json`，因此未生成 `p6/analysis/teacher_b0_complementarity.csv`，也不编造 UNK 分桶或互补指标；缺失输入、计划字段与解阻方法见 §7 与 `p6/analysis/e7_pending_b0.json`。');
report.push('');
report.push('## 2. 数据、口径与特征定义');
report.push('');
report.push('- 预测来源：`p6/teacher_val_predictions.csv`（E3，1,200 篇，全部 `n_valid=10`，`teacher_status=ok`；与 `p6/data/texts.jsonl` 的 val split 一一匹配）。');
report.push(`- 未使用留出集：读取 \`texts.jsonl\` 时仅保留 train（${nTextLines.train} 篇，用于固定分位阈值）和 val（${nTextLines.val} 篇，用于本报告）；holdout ${nTextLines.holdout_ignored} 篇被丢弃且未进入任何统计。工作区不存在测试集文本。`);
report.push('- 特征定义（冻结，见 `p6/analysis/e7_full.json`）：');
report.push('  - Greek/Arabic/Latin：小写化后按 Unicode 字母/数字/组合记号连续段切词；TTR = 唯一词数/总词数；`rep3` = 重复 3-gram 占全部 3-gram 的比例。');
report.push('  - Classical Chinese：无分词器，按单个汉字切分；TTR = 唯一汉字数/总汉字数；`rep3` = 重复汉字 3-gram 占比。');
report.push('  - TTR/`rep3` 的 Q1–Q4 分位阈值**按语言分别从 train split 计算**（Q1_low≤q1，Q4_high>q3；TTR 越高越多样，rep3 越高越重复）。');
report.push('- 长度桶固定为 `<=250`、`251-500`、`501-1000`、`>1000` 字符（使用冻结的 `n_chars`）。');
report.push('- 置信度桶：`unanimous_10of10`（10/10）、`high_8to9of10`（8–9/10）、`medium_6to7of10`（6–7/10）、`tie_5of10`（5:5）。');
report.push('- 错误定义与既有 `teacher_error_cases.csv` 一致：`majority_label != y_true`；带完整上下文字段的 168 篇明细在 `analysis/error_cases.csv`。');
report.push('- E5 属性全部门控失败（`attribute_enabled=false`），本报告不做属性切片或属性结论。');
report.push('');
report.push('## 3. 总体与语言切片');
report.push('');
report.push(mdTable(
  ['范围', '文本数', 'HWT', 'LGT', 'accuracy', 'macro-F1', 'recall_0', 'recall_1', '错误率', '错误数', 'Brier'],
  [
    ['ALL', overall.n_texts, overall.n_hwt, overall.n_lgt, f4(overall.accuracy), f4(overall.macro_f1), f4(overall.recall_0), f4(overall.recall_1), pct(overall.error_rate), overall.error_count, f4(overall.brier)],
    ...langSlices.map((r) => [r.lang, r.n_texts, r.n_hwt, r.n_lgt, f4(r.accuracy), f4(r.macro_f1), f4(r.recall_0), f4(r.recall_1), pct(r.error_rate), r.error_count, f4(r.brier)]),
    ['启用语言合计（3）', enabledSlice.n_texts, enabledSlice.n_hwt, enabledSlice.n_lgt, f4(enabledSlice.accuracy), f4(enabledSlice.macro_f1), f4(enabledSlice.recall_0), f4(enabledSlice.recall_1), pct(enabledSlice.error_rate), enabledSlice.error_count, f4(enabledSlice.brier)],
    ['禁用语言合计（Arabic）', disabledSlice.n_texts, disabledSlice.n_hwt, disabledSlice.n_lgt, f4(disabledSlice.accuracy), f4(disabledSlice.macro_f1), f4(disabledSlice.recall_0), f4(disabledSlice.recall_1), pct(disabledSlice.error_rate), disabledSlice.error_count, f4(disabledSlice.brier)]
  ]
));
report.push('');
report.push('- E3 为每语言 150 HWT/150 LGT 的平衡验证，accuracy 不是自然先验（train 为 1:5）下的部署估计；跨语言比较应看 macro-F1 与两类召回。');
report.push(`- 角色差异：HWT 切片错误率 ${pct(sideRows.find((r) => r.bucket === 'HWT').error_rate)}（人类被判 AI），LGT 切片错误率 ${pct(sideRows.find((r) => r.bucket === 'LGT').error_rate)}（AI 被判人类）。教师对 AI 类的漏检（FN=${errorSummary.FN_AI_as_human}）远多于对人类类的误报（FP=${errorSummary.FP_human_as_AI}），硬多数决策明显偏向人类类；这与 E4 自然先验下 recall_1 低于 recall_0 的方向一致，P5 应使用 p_ai_smooth 保留概率信号。`);
report.push('');
report.push('## 4. 长度、TTR 与重复度切片');
report.push('');
report.push('### 4.1 字符长度');
report.push('');
report.push(mdTable(
  ['长度桶', '文本数', 'HWT', 'LGT', 'accuracy', 'macro-F1', 'recall_0', 'recall_1', '错误率', '错误数'],
  lenRows.map((r) => [r.bucket, r.n_texts, r.n_hwt, r.n_lgt, f4(r.accuracy), f4(r.macro_f1), f4(r.recall_0), f4(r.recall_1), pct(r.error_rate), r.error_count])
));
report.push('');
report.push('### 4.2 TTR 分位桶（按语言训练分布）');
report.push('');
report.push(mdTable(
  ['TTR 桶', '文本数', 'HWT', 'LGT', 'accuracy', 'macro-F1', 'recall_0', 'recall_1', '错误率', '错误数'],
  ttrRows.map((r) => [r.bucket, r.n_texts, r.n_hwt, r.n_lgt, f4(r.accuracy), f4(r.macro_f1), f4(r.recall_0), f4(r.recall_1), pct(r.error_rate), r.error_count])
));
report.push('');
report.push('### 4.3 重复 3-gram 分位桶（按语言训练分布）');
report.push('');
report.push(mdTable(
  ['rep3 桶', '文本数', 'HWT', 'LGT', 'accuracy', 'macro-F1', 'recall_0', 'recall_1', '错误率', '错误数'],
  repRows.map((r) => [r.bucket, r.n_texts, r.n_hwt, r.n_lgt, f4(r.accuracy), f4(r.macro_f1), f4(r.recall_0), f4(r.recall_1), pct(r.error_rate), r.error_count])
));
report.push('');
report.push('- 特征阈值（每语言 train split）：');
report.push('');
report.push(mdTable(
  ['语言', 'train 篇数', 'TTR q1/q2/q3', 'rep3 q1/q2/q3'],
  LANGS.map((l) => [l, thresholds[l].n_train_texts, `${thresholds[l].ttr.q1} / ${thresholds[l].ttr.q2} / ${thresholds[l].ttr.q3}`, `${thresholds[l].rep3.q1} / ${thresholds[l].rep3.q2} / ${thresholds[l].rep3.q3}`])
));
report.push('');
report.push(`- 分桶非等频说明：TTR 桶为 ${ttrRows.map((r) => `${r.bucket}=${r.n_texts}`).join('、')}；rep3 桶为 ${repRows.map((r) => `${r.bucket}=${r.n_texts}`).join('、')}。rep3 的分位阈值在多数语言退化为 0（见上表），因此 Q1_low 集中了大量文本；这些是按 train 阈值得到的真实分桶，不能当作等频四分位解读。`);
report.push('- 逐语言 × 长度/TTR/rep3/置信度的交叉切片见 `p6/analysis/ood_slices.csv`（维度名 `language_x_*`），各单元格样本量较小，仅作探索性参考。');
report.push('');
report.push('## 5. 置信度与一致性切片');
report.push('');
report.push(mdTable(
  ['一致度桶', '文本数', 'HWT', 'LGT', 'accuracy', 'macro-F1', 'recall_0', 'recall_1', '错误率', '错误数'],
  agreeRows.map((r) => [r.bucket, r.n_texts, r.n_hwt, r.n_lgt, f4(r.accuracy), f4(r.macro_f1), f4(r.recall_0), f4(r.recall_1), pct(r.error_rate), r.error_count])
));
report.push('');
report.push(`- 平票桶 ${tieCount} 篇${tieAllLgt ? '全部为 LGT（y_true=1）' : ''}，缺少人类类，因此 macro-F1/recall_0 为 NA；accuracy 不宜单独解读。`);
report.push('- 高一致错误说明“教师重复采样一致”不等于“正确”；E6 已给出按 majority_frac 降权的验证集实验建议，本报告不修改任何标签。');
report.push('');
report.push('## 6. 错误案例');
report.push('');
report.push('逐语言错误数：');
report.push('');
report.push(mdTable(
  ['语言', '文本数', '错误数', '错误率', 'FP（人类→AI）', 'FN（AI→人类）', '高一致错误', '全票一致错误'],
  LANGS.map((l) => {
    const s = errorSummary.by_language[l];
    return [l, s.n_texts, s.n_errors, pct(s.error_rate), s.FP_human_as_AI, s.FN_AI_as_human, s.high_confidence_errors, s.unanimous_errors];
  }).concat([['ALL', overall.n_texts, errorSummary.total, pct(overall.error_rate), errorSummary.FP_human_as_AI, errorSummary.FN_AI_as_human, errorSummary.high_confidence_errors, errorSummary.unanimous_errors]])
));
report.push('');
report.push('以下每语言每种错误类型展示最多 2 个“最自信”的错误（FP 按 p_ai 降序、FN 按 p_ai 升序；其余全部 168 条见 CSV）。');
report.push('');
report.push(mdTable(
  ['语言', '类型', 'y_true', 'pred', 'p_ai', 'agreement', 'n_chars', 'heuristic_tags', '摘要'],
  examples.map((e) => [e.language, e.error_type, e.y_true, e.majority_label, f4(e.p_ai), f4(e.agreement), e.n_chars, e.heuristic_tags, e.text_excerpt])
));
report.push('');
report.push('**关于可解释类别**：`error_cases.csv` 的 `heuristic_tags` 只包含可从文本/数值客观计算的代理标签（`short_text`、`long_text`、`low_ttr`/`high_ttr`、`low_rep3`/`high_rep3`、`high_conf_error`、`unanimous_but_wrong`、`low_agreement`、`tie_predicted_AI`）。计划中的语义类别（专名、现代词、高 UNK、风格模仿、疑似标签噪声）需要人工阅读或额外资源；`manual_category` 留空，**未自动编造语义标注**。高 UNK 也因缺少 `vocab.json` 而阻塞（见 §7）。');
report.push('');
report.push('## 7. 与 B0 的互补性（blocked）');
report.push('');
report.push('- 目标：在相同 1,200 条 E3 验证文本上比较教师与 B0 的错误重叠，并计算 UNK 比例切片、Spearman 相关和条件准确率（不拟合融合）。');
report.push('- 阻塞原因：P6 工作区只有 `data/`、`p6/`、方案文档和 `try_api.py`；没有 B0 验证预测，也没有 B0 `vocab.json`/分词器产物。因此 **`p6/analysis/teacher_b0_complementarity.csv` 未生成**，以免伪造数据；`p6/analysis/e7_pending_b0.json` 记录了缺失输入与解除阻塞的步骤。');
report.push('- 补跑所需输入（只允许 val，不得使用 holdout/test）：');
report.push('  1. B0 在相同 1,200 个 E3 `text_id` 上的预测：`text_id, language, split, y_true, pred_b0, p_ai_b0/score`；');
report.push('  2. B0 词表（如 `vocab.json`）：用于 UNK 比例 = 文内未登录词数/总词数，按 train 分布分桶 `0`、`0-5%`、`5-10%`、`>10%`。');
report.push('- 补跑后计划输出列：`text_id, language, group_id, y_true, teacher_pred, teacher_p_ai, b0_pred, b0_p_ai, teacher_correct, b0_correct, overlap_category`；其中 `overlap_category` ∈ `{both_correct, teacher_wrong_b0_right, teacher_right_b0_wrong, both_wrong}`。');
report.push('- 计划条件准确率与相关：Spearman(teacher p_ai, B0 score)；P(teacher correct | B0 wrong)、P(B0 correct | teacher wrong)；四格错误重叠计数；互补增益只做占位统计，不拟合融合权重。');
report.push('- 这些步骤不需要教师 API 调用，但需要 P3/P4 的 B0 产物与词表；当前无法执行。');
report.push('');
report.push('## 8. 限制与 OOD 说明');
report.push('');
report.push('- **无生成器字段**：`texts.jsonl` 只有 `text_id/group_id/language/split/side/y_true/text/n_chars/record_ids`，没有生成器/模型/来源字段，因此无法做真正的 leave-one-generator-out（LOO）；本报告只能做语言/长度/多样性/重复度/角色/置信度切片，是内部 OOD 代理，不等于官方 OOD 测试。');
report.push('- E3 是平衡验证集（150 HWT + 150 LGT/语言），且仅 1,200 篇；切片样本量小、未做多重比较/显著性检验，桶间差异应视为探索性描述。');
report.push('- 长度、TTR、rep3 的阈值虽固定在 train 分布上，但仍可能与其他因素（语言、题材、组结构）混杂，不能解释为因果。');
report.push('- 无 `manual_category` 语义标注、无 UNK 切片、无 B0 预测；这些是明确未完成且已记录为 blocked/待人工的部分。');
report.push('- 本报告不使用 holdout 或测试集；p5/p7 若希望在这些切片上评估 B0/学生，应复用同一冻结阈值并在验证集上进行。');
report.push('');
report.push('## 9. 对 P5/P7/P2 的建议');
report.push('');
report.push('1. P5 继续只在 3 个 `soft_label_enabled` 语言上使用教师软标签；Arabic 保持 B0 fallback，不得补造教师标签。E7 显示 Arabic macro-F1 明显更弱，不应因 KD-X 预案而放宽门控。');
report.push('2. 使用 `p_ai_smooth` 软标签而非只依赖 `majority_label`：E7 显示硬多数决策明显偏向人类类（recall_0=0.9967 vs recall_1=0.7233，FP=2/FN=166）。同时不丢弃低一致样本：结合 E6，在 P5 **验证集**上比较“全量 / 低 majority_frac 降权 / 只用高一致”三档；最终权重/阈值由 P5 验证集与 P7 冻结，不能看测试集。');
report.push('3. 把本报告的 `length_bucket`、`ttr_quartile`、`rep3_quartile` 阈值与 `ood_slices.csv` 作为诊断切片；P7/P2 可在同一验证集上对 B0/学生做切片报告，用于误差分析，但不应据此反复调参。');
report.push('4. 待 P3/P4 提供 B0 验证预测与 `vocab.json` 后，运行 §7 的互补性补跑并生成 `teacher_b0_complementarity.csv`；在拿到这些产物前，P7/P2 不应假设 P6 已有互补性结论。');
report.push('5. 语义错误类别（专名/现代词/风格模仿/疑似标签噪声）由人工复核 `error_cases.csv` 的 `manual_category` 补全；在补全前只能使用 `heuristic_tags`。');
report.push('');
report.push('## 10. 产物与复现');
report.push('');
report.push('- `p6/analysis/ood_error_analysis.md`（本报告）');
report.push('- `p6/analysis/ood_slices.csv`（全部切片：语言、长度、TTR、rep3、角色、置信度、门控分组及 `language_x_*` 交叉）');
report.push('- `p6/analysis/error_cases.csv`（168 篇错误，含文本摘要与启发式标签；`manual_category` 留空）');
report.push('- `p6/analysis/e7_pending_b0.json`（B0 互补性与 UNK 切片 blocked 的输入/输出契约）');
report.push('- `p6/analysis/e7_full.json`（阈值、全部切片数值、错误汇总与门控信息）');
report.push('- `p6/analysis/teacher_b0_complementarity.csv`：**blocked，未生成**');
report.push('- 复现：在仓库根目录运行 `node p6/scripts/analyze_e7.mjs`（无 API 调用；不读取 holdout 统计）。');
report.push('');

fs.writeFileSync(path.join(P6, 'analysis', 'ood_error_analysis.md'), report.join('\n'));

const e7Full = {
  dataset: 'E3_teacher_val',
  n_texts: 1200,
  no_api: true,
  holdout_used: false,
  test_used: false,
  gate: {
    soft_label_enabled_languages: enabledLangs,
    soft_label_disabled_languages: disabledLangs,
    attribute_enabled_languages: gate.summary.attribute_enabled_languages || []
  },
  tokenization: {
    'Ancient Greek': 'lowercased Unicode letter/digit/combining-mark sequences (word-level)',
    Arabic: 'lowercased Unicode letter/digit/combining-mark sequences (word-level)',
    'Classical Chinese': 'individual Han characters (single-character tokens; no segmentation)',
    Latin: 'lowercased Unicode letter/digit/combining-mark sequences (word-level)'
  },
  feature_definitions: {
    ttr: 'unique tokens / total tokens',
    rep3: 'repeated 3-gram occurrences / all 3-gram occurrences',
    quartile_rule: 'Q1_low <= q1; Q2 <= q2; Q3 <= q3; Q4_high > q3; per-language thresholds from train split',
    length_buckets: LENGTH_BUCKETS,
    agreement_buckets: AGREE_BUCKETS
  },
  n_texts_lines: nTextLines,
  thresholds_by_language: thresholds,
  slices: sliceRows,
  error_summary: errorSummary,
  error_cases_file: 'p6/analysis/error_cases.csv',
  error_cases_notes: 'All 168 E3 errors; objective heuristic_tags only; manual_category blank; text_excerpt truncated to 80 code points.',
  b0_complementarity: {
    status: pendingB0.status,
    output_file: pendingB0.blocked_output,
    created: false,
    pending_file: 'p6/analysis/e7_pending_b0.json'
  }
};
fs.writeFileSync(path.join(P6, 'analysis', 'e7_full.json'), JSON.stringify(e7Full, null, 2) + '\n');

console.log(`E7 done: slices=${sliceRows.length}, errors=${errors.length}, thresholds languages=${LANGS.length}`);
console.log(`overall accuracy=${overall.accuracy} macro_f1=${overall.macro_f1} recall_0=${overall.recall_0} recall_1=${overall.recall_1}`);
console.log('by language:', JSON.stringify(errorSummary.by_language));
