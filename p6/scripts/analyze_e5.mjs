import fs from 'node:fs';
import path from 'node:path';
import {
  P6, ensureDirs, loadPhaseCache, promptPayload, scanAllCaches
} from './lib.mjs';
import {
  mean, round, quantile, toCsv
} from './metrics.mjs';

ensureDirs();

const LANGS_ORDER = ['Ancient Greek', 'Arabic', 'Classical Chinese', 'Latin'];
const ATTRS = [
  'classical_naturalness', 'modern_trace', 'syntactic_regularity',
  'repetition', 'rhetorical_naturalness', 'stylistic_consistency'
];
const cfg = JSON.parse(fs.readFileSync(path.join(P6, 'config', 'teacher_config.json'), 'utf8'));
const attrCfg = JSON.parse(fs.readFileSync(path.join(P6, 'config', 'attribute_gate.json'), 'utf8'));
const gate = JSON.parse(fs.readFileSync(path.join(P6, 'teacher_gate.json'), 'utf8'));
const rows = loadPhaseCache('E5');
const sample = JSON.parse(fs.readFileSync(path.join(P6, 'data', 'samples', 'sample_e5_gated.json'), 'utf8'));
const evaluated = gate.summary.attribute_pending_languages.length
  ? gate.summary.attribute_pending_languages
  : (gate.summary.E5_evaluated_languages?.length
    ? gate.summary.E5_evaluated_languages
    : [...new Set(sample.rows.map((r) => r.language))]);
const sampleIds = new Set(sample.rows.map((r) => r.text_id));
const textMeta = new Map(
  fs.readFileSync(path.join(P6, 'data', 'texts.jsonl'), 'utf8').trim().split('\n')
    .map((l) => JSON.parse(l)).map((t) => [t.text_id, t])
);

// -------- validation --------
const problems = [];
if (attrCfg.teacher !== undefined) problems.push('unexpected attribute config shape');
if (cfg.G0_status !== 'allowed_offline_distill') problems.push(`G0_status=${cfg.G0_status}`);
if (cfg.model !== 'deepseek-v4.1-flash') problems.push(`unexpected model ${cfg.model}`);
if (rows.some((r) => r.model !== cfg.model)) problems.push('E5 model mismatch');
if (rows.some((r) => r.prompt_id !== attrCfg.prompt_id)) problems.push('E5 prompt mismatch');
if (rows.some((r) => r.split !== 'train')) problems.push('E5 contains non-train rows');
if (rows.some((r) => !evaluated.includes(r.language))) problems.push('E5 contains language not in attribute_pending');
if (rows.some((r) => !sampleIds.has(r.text_id))) problems.push('E5 text outside sample_e5_gated.json');

const promptShaByLang = {};
for (const l of LANGS_ORDER) promptShaByLang[l] = promptPayload('TP_ATTR', 'placeholder', l).prompt_sha;
if (rows.some((r) => r.prompt_sha !== promptShaByLang[r.language])) problems.push('E5 prompt_sha mismatch');
if (problems.length) throw new Error('E5 validation failed:\n' + problems.slice(0, 20).join('\n'));

const totalTokensE5 = rows.reduce((s, r) => s + Number(r.accounted_tokens || 0), 0);
const allCache = scanAllCaches();

// -------- aggregate raw attribute calls --------
const byText = new Map();
for (const r of rows) {
  if (!byText.has(r.text_id)) byText.set(r.text_id, []);
  byText.get(r.text_id).push(r);
}
const entries = [];
for (const [textId, calls] of byText) {
  const sorted = [...calls].sort((a, b) => a.sample_idx - b.sample_idx);
  const valid = sorted.filter((r) => r.parsed?.ok);
  const meta = textMeta.get(textId);
  const entry = {
    text_id: textId,
    language: sorted[0].language,
    group_id: sorted[0].group_id,
    side: sorted[0].side,
    y_true: Number(sorted[0].y_true),
    split: sorted[0].split,
    n_chars: meta?.n_chars ?? null,
    n_requested: attrCfg.k_repeats,
    n_attempts: sorted.length,
    n_valid: valid.length,
    valid_calls: valid,
    all_calls: sorted,
    means: {},
    sds: {},
    attribute_status: valid.length >= attrCfg.k_repeats ? 'ok' : (valid.length > 0 ? 'low_n' : 'parse_failed')
  };
  for (const a of ATTRS) {
    const vals = valid.map((r) => r.parsed.attrs[a]);
    entry.means[a] = vals.length ? mean(vals) : null;
    entry.sds[a] = vals.length >= 2 ? Math.sqrt(vals.reduce((s, x) => s + (x - entry.means[a]) ** 2, 0) / (vals.length - 1)) : null;
  }
  entries.push(entry);
}
entries.sort((a, b) => {
  const li = LANGS_ORDER.indexOf(a.language) - LANGS_ORDER.indexOf(b.language);
  if (li) return li;
  return a.text_id.localeCompare(b.text_id);
});

const byLang = {};
for (const lang of evaluated) byLang[lang] = entries.filter((e) => e.language === lang);

// -------- statistics --------
function ranks(arr) {
  const n = arr.length;
  const idx = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const out = Array(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && idx[j + 1].v === idx[i].v) j++;
    const r = (i + 1 + j + 1) / 2;
    for (let k = i; k <= j; k++) out[idx[k].i] = r;
    i = j + 1;
  }
  return out;
}
function pearson(x, y) {
  const n = x.length;
  if (n < 2) return null;
  const mx = mean(x), my = mean(y);
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = x[i] - mx, dy = y[i] - my;
    sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
  }
  if (sxx === 0 || syy === 0) return null;
  return sxy / Math.sqrt(sxx * syy);
}
function spearman(x, y) {
  if (x.length !== y.length || x.length < 2) return null;
  return pearson(ranks(x), ranks(y));
}
function icc21(matrix) {
  const n = matrix.length;
  if (n < 2) return { icc: null, note: 'not_enough_subjects', n, k: matrix[0]?.length ?? 0 };
  const k = matrix[0].length;
  if (k < 2 || matrix.some((r) => r.length !== k)) return { icc: null, note: 'irregular_matrix', n, k };
  let grand = 0;
  for (const row of matrix) for (const x of row) grand += x;
  grand /= n * k;
  const rowMeans = matrix.map((row) => mean(row));
  const colMeans = Array.from({ length: k }, (_, j) => mean(matrix.map((row) => row[j])));
  const ssr = k * rowMeans.reduce((s, m) => s + (m - grand) ** 2, 0);
  const ssc = n * colMeans.reduce((s, m) => s + (m - grand) ** 2, 0);
  const sst = matrix.reduce((s, row) => s + row.reduce((s2, x) => s2 + (x - grand) ** 2, 0), 0);
  const sse = sst - ssr - ssc;
  const msr = ssr / (n - 1);
  const msc = ssc / (k - 1);
  const mse = sse / ((n - 1) * (k - 1));
  const denom = msr + (k - 1) * mse + (k / n) * (msc - mse);
  if (Math.abs(denom) < 1e-12) return { icc: null, note: 'zero_variance', n, k, msr, msc, mse };
  return { icc: (msr - mse) / denom, note: '', n, k, msr, msc, mse };
}

const parseByLang = {};
for (const lang of evaluated) {
  const rr = rows.filter((r) => r.language === lang);
  parseByLang[lang] = {
    calls: rr.length,
    valid: rr.filter((r) => r.parsed?.ok).length,
    parse_success: rr.filter((r) => r.parsed?.ok).length / rr.length,
    parse_failed_calls: rr.filter((r) => !r.parsed?.ok).length,
    transport_failed_calls: rr.filter((r) => !(Number(r.http_status) >= 200 && Number(r.http_status) < 300)).length,
    truncation_calls: rr.filter((r) => r.finish_reason === 'length').length
  };
}

const validationRows = [];
for (const lang of evaluated) {
  const tt = byLang[lang];
  const parseSuccess = parseByLang[lang].parse_success;
  const parseOk = parseSuccess >= attrCfg.thresholds.attribute_parse_success_min;
  const teacherMacro = gate.languages[lang].metrics.macro_f1;
  for (const attr of ATTRS) {
    const raw = tt.flatMap((e) => e.valid_calls.map((r) => r.parsed.attrs[attr]));
    const frac0 = raw.length ? raw.filter((x) => x === 0).length / raw.length : null;
    const frac100 = raw.length ? raw.filter((x) => x === 100).length / raw.length : null;
    const boundaryMax = frac0 == null || frac100 == null ? null : Math.max(frac0, frac100);
    const boundaryOk = boundaryMax != null && boundaryMax < attrCfg.thresholds.severe_boundary_fraction_max;
    const complete = tt.filter((e) => e.valid_calls.length >= attrCfg.k_repeats);
    const matrix = complete.map((e) => e.valid_calls.slice(0, attrCfg.k_repeats).map((r) => r.parsed.attrs[attr]));
    const iccRes = icc21(matrix);
    const means = tt.filter((e) => e.means[attr] != null).map((e) => e.means[attr]);
    const y = tt.filter((e) => e.means[attr] != null).map((e) => e.y_true);
    const rho = spearman(means, y);
    const expected = attrCfg.attribute_expected_direction[attr];
    const directionOk = rho != null && (expected === 'positive' ? rho > 0 : rho < 0);
    const absRhoOk = rho != null && Math.abs(rho) >= attrCfg.thresholds.abs_spearman_min;
    const iccOk = iccRes.icc != null && iccRes.icc >= attrCfg.thresholds.icc_2_1_min;
    const usable = parseOk && iccOk && absRhoOk && directionOk && boundaryOk;
    const reasons = [];
    if (!parseOk) reasons.push('parse_success < 0.95');
    if (!iccOk) reasons.push(iccRes.icc == null ? `icc undefined (${iccRes.note})` : `icc ${iccRes.icc.toFixed(4)} < 0.60`);
    if (!absRhoOk) reasons.push(rho == null ? 'spearman undefined' : `|rho| ${Math.abs(rho).toFixed(4)} < 0.30`);
    if (!directionOk) reasons.push(`direction ${rho == null ? 'NA' : rho.toFixed(4)} != ${expected}`);
    if (!boundaryOk) reasons.push(boundaryMax == null ? 'boundary undefined' : `boundary ${boundaryMax.toFixed(4)} >= 0.90`);
    validationRows.push({
      language: lang,
      attribute: attr,
      n_texts: tt.length,
      n_valid_scores: raw.length,
      n_complete_for_icc: complete.length,
      parse_success: round(parseSuccess),
      teacher_macro_f1: teacherMacro,
      teacher_macro_f1_premise_ge_0_75: teacherMacro >= attrCfg.thresholds.teacher_macro_f1_min,
      language_soft_label_enabled: gate.languages[lang].soft_label_enabled,
      mean_score: round(mean(raw)),
      sd_score: raw.length >= 2 ? round(Math.sqrt(raw.reduce((s, x) => s + (x - mean(raw)) ** 2, 0) / (raw.length - 1))) : null,
      frac_at_0: round(frac0),
      frac_at_100: round(frac100),
      boundary_max: round(boundaryMax),
      boundary_ok: boundaryOk,
      icc_2_1: round(iccRes.icc),
      icc_note: iccRes.note,
      spearman_rho: round(rho),
      expected_direction: expected,
      direction_ok: directionOk,
      abs_rho_ge_0_30: absRhoOk,
      icc_ok: iccOk,
      attribute_usable: usable,
      reason: usable ? '' : reasons.join('; ')
    });
  }
}

const validationCols = [
  'language', 'attribute', 'n_texts', 'n_valid_scores', 'n_complete_for_icc', 'parse_success',
  'teacher_macro_f1', 'teacher_macro_f1_premise_ge_0_75', 'language_soft_label_enabled',
  'mean_score', 'sd_score', 'frac_at_0', 'frac_at_100', 'boundary_max', 'boundary_ok',
  'icc_2_1', 'icc_note', 'spearman_rho', 'expected_direction', 'direction_ok',
  'abs_rho_ge_0_30', 'icc_ok', 'attribute_usable', 'reason'
];
fs.writeFileSync(path.join(P6, 'analysis', 'attribute_validation.csv'), toCsv(validationRows, validationCols));

// -------- language-level attribute gate --------
const languageGate = {};
for (const lang of evaluated) {
  const vrows = validationRows.filter((r) => r.language === lang);
  const parseSuccess = parseByLang[lang].parse_success;
  const parseOk = parseSuccess >= attrCfg.thresholds.attribute_parse_success_min;
  const teacherMacro = gate.languages[lang].metrics.macro_f1;
  const macroOk = teacherMacro >= attrCfg.thresholds.teacher_macro_f1_min;
  const usableAttrs = vrows.filter((r) => r.attribute_usable).map((r) => r.attribute);
  const usableCount = usableAttrs.length;
  const enabled = gate.languages[lang].soft_label_enabled && macroOk && parseOk && usableCount >= attrCfg.thresholds.min_usable_attributes;
  const reasons = [];
  if (!gate.languages[lang].soft_label_enabled) reasons.push('soft-label gate not passed');
  if (!macroOk) reasons.push(`teacher_macro_f1 ${teacherMacro.toFixed(4)} < 0.75`);
  if (!parseOk) reasons.push(`attribute_parse_success ${parseSuccess.toFixed(4)} < 0.95`);
  if (usableCount < attrCfg.thresholds.min_usable_attributes) reasons.push(`usable_attributes ${usableCount} < ${attrCfg.thresholds.min_usable_attributes}`);
  const tier = enabled ? 'A' : (gate.languages[lang].soft_label_enabled ? 'B' : 'C');
  languageGate[lang] = {
    attribute_enabled: enabled,
    attribute_status: enabled ? 'enabled' : 'failed',
    tier,
    attribute_reasons: reasons,
    attribute_checks: {
      soft_label_enabled: gate.languages[lang].soft_label_enabled,
      teacher_macro_f1: teacherMacro,
      teacher_macro_f1_premise_ge_0_75: macroOk,
      attribute_parse_success: round(parseSuccess),
      attribute_parse_success_ge_0_95: parseOk,
      usable_attribute_count: usableCount,
      usable_attributes: usableAttrs,
      min_usable_attributes: attrCfg.thresholds.min_usable_attributes
    },
    attribute_validation: Object.fromEntries(vrows.map((r) => [r.attribute, {
      icc_2_1: r.icc_2_1,
      spearman_rho: r.spearman_rho,
      expected_direction: r.expected_direction,
      direction_ok: r.direction_ok,
      abs_rho_ge_0_30: r.abs_rho_ge_0_30,
      boundary_max: r.boundary_max,
      boundary_ok: r.boundary_ok,
      attribute_usable: r.attribute_usable,
      reason: r.reason
    }]))
  };
}

// -------- teacher_attributes.csv --------
const attrCols = [
  'text_id', 'language', 'group_id', 'side', 'y_true', 'split', 'n_chars',
  'n_requested', 'n_attempts', 'n_valid', 'attribute_status',
  ...ATTRS, ...ATTRS.map((a) => a + '_sd'),
  'prompt_id', 'prompt_sha', 'model', 'attribute_enabled'
];
const attrRows = entries.map((e) => ({
  text_id: e.text_id,
  language: e.language,
  group_id: e.group_id,
  side: e.side,
  y_true: e.y_true,
  split: e.split,
  n_chars: e.n_chars,
  n_requested: e.n_requested,
  n_attempts: e.n_attempts,
  n_valid: e.n_valid,
  attribute_status: e.attribute_status,
  ...Object.fromEntries(ATTRS.map((a) => [a, e.means[a] == null ? null : round(e.means[a], 2)])),
  ...Object.fromEntries(ATTRS.map((a) => [a + '_sd', e.sds[a] == null ? null : round(e.sds[a], 2)])),
  prompt_id: attrCfg.prompt_id,
  prompt_sha: promptShaByLang[e.language],
  model: cfg.model,
  attribute_enabled: languageGate[e.language].attribute_enabled
}));
fs.writeFileSync(path.join(P6, 'teacher_attributes.csv'), toCsv(attrRows, attrCols));

// -------- pairwise attribute Spearman correlation --------
const pairRows = [];
for (const lang of evaluated) {
  const tt = byLang[lang].filter((e) => Object.values(e.means).every((v) => v != null));
  for (let i = 0; i < ATTRS.length; i++) {
    for (let j = i + 1; j < ATTRS.length; j++) {
      const a = ATTRS[i], b = ATTRS[j];
      const rho = spearman(tt.map((e) => e.means[a]), tt.map((e) => e.means[b]));
      pairRows.push({
        language: lang, attribute_a: a, attribute_b: b,
        n_texts: tt.length, spearman_rho: round(rho), abs_rho: rho == null ? null : round(Math.abs(rho)),
        high_collinearity_ge_0_7: rho != null && Math.abs(rho) >= 0.7
      });
    }
  }
}
fs.writeFileSync(path.join(P6, 'analysis', 'attribute_pairwise_correlation.csv'), toCsv(pairRows, [
  'language', 'attribute_a', 'attribute_b', 'n_texts', 'spearman_rho', 'abs_rho', 'high_collinearity_ge_0_7'
]));

// -------- update teacher_gate.json --------
const enabledAttrLangs = evaluated.filter((l) => languageGate[l].attribute_enabled);
const failedAttrLangs = evaluated.filter((l) => !languageGate[l].attribute_enabled);
for (const lang of evaluated) {
  const g = gate.languages[lang];
  g.attribute_enabled = languageGate[lang].attribute_enabled;
  g.attribute_status = languageGate[lang].attribute_status;
  g.tier = languageGate[lang].tier;
  g.attribute_reasons = languageGate[lang].attribute_reasons;
  g.attribute_checks = languageGate[lang].attribute_checks;
  g.attribute_validation = languageGate[lang].attribute_validation;
  g.attribute_note = languageGate[lang].attribute_enabled
    ? 'E5 attribute gate passed; attribute_enabled=true for the 900-text train subset analysis.'
    : 'E5 attribute gate failed; attribute_enabled=false.';
}
gate.summary.attribute_enabled_languages = enabledAttrLangs;
gate.summary.attribute_pending_languages = [];
gate.summary.attribute_failed_languages = failedAttrLangs;
gate.summary.attribute_not_evaluated_languages = LANGS_ORDER.filter((l) => !evaluated.includes(l));
gate.summary.E5_evaluated_languages = evaluated;
gate.attribute_gate = {
  config: 'p6/config/attribute_gate.json',
  prompt_id: attrCfg.prompt_id,
  model: cfg.model,
  k_repeats: attrCfg.k_repeats,
  thresholds: attrCfg.thresholds,
  attribute_expected_direction: attrCfg.attribute_expected_direction
};
gate.generated_at = new Date().toISOString();
fs.writeFileSync(path.join(P6, 'teacher_gate.json'), JSON.stringify(gate, null, 2) + '\n');

// -------- full JSON --------
const full = {
  schema: 'p6-attribute-validation-full-v1',
  config: attrCfg,
  run: {
    phase: 'E5',
    calls: rows.length,
    sample_texts: entries.length,
    valid_calls: rows.filter((r) => r.parsed?.ok).length,
    parse_failed_calls: rows.filter((r) => !r.parsed?.ok).length,
    total_tokens_E5: totalTokensE5,
    total_tokens_all_caches_including_archived: allCache.totalTokens,
    total_calls_all_caches_including_archived: allCache.calls
  },
  parse_by_language: parseByLang,
  attributes: validationRows,
  pairwise_correlation: pairRows,
  language_gate: languageGate,
  gate_summary: gate.summary,
  caveats: [
    'Attribute gate thresholds and expected Spearman directions were frozen in p6/config/attribute_gate.json before E5 started.',
    'ICC(2,1) is computed on texts with 3 valid ratings; one Chinese text had 3 base parse failures (misspelled syntactic_regularness) and 2 valid retries, so it is low_n and excluded from complete-case ICC.',
    'Attribute scores are only for the 900-text train subset (300 per evaluated language; 150 HWT + 150 LGT), not full-train labeling.',
    'The 1:5 weighted/prior caveat from E3 does not apply here because E5 is balanced within language.'
  ]
};
fs.writeFileSync(path.join(P6, 'analysis', 'attribute_validation_full.json'), JSON.stringify(full, null, 2) + '\n');

// -------- Markdown attribute validation report --------
const f4 = (x) => (x == null ? 'NA' : Number(x).toFixed(4));
const f2 = (x) => (x == null ? 'NA' : Number(x).toFixed(2));
const pct = (x) => (x == null ? 'NA' : (Number(x) * 100).toFixed(2) + '%');
const mdTable = (headers, cells) => [
  '| ' + headers.join(' | ') + ' |',
  '| ' + headers.map(() => '---').join(' | ') + ' |',
  ...cells.map((r) => '| ' + r.join(' | ') + ' |')
].join('\n');

const costTable = mdTable(
  ['语言', '文本', '调用', '解析成功率', 'n_valid 最小/均值', 'low_n', '平均 token/次', 'p50/p95 token'],
  evaluated.map((l) => {
    const tt = byLang[l];
    const rr = rows.filter((r) => r.language === l);
    const tok = rr.map((r) => Number(r.accounted_tokens || 0));
    const q = parseByLang[l];
    return [
      l, tt.length, q.calls, pct(q.parse_success), `${Math.min(...tt.map((e) => e.n_valid))}/${f2(mean(tt.map((e) => e.n_valid)))}`,
      tt.filter((e) => e.n_valid < attrCfg.k_repeats).length, f2(mean(tok)), `${f2(quantile(tok, 0.5))}/${f2(quantile(tok, 0.95))}`
    ];
  })
);
const languageGateTable = mdTable(
  ['语言', 'teacher macro-F1', '解析成功率', '可用属性数', 'attribute_enabled', 'Tier', '原因'],
  evaluated.map((l) => {
    const g = languageGate[l];
    const c = g.attribute_checks;
    return [l, f4(c.teacher_macro_f1), pct(c.attribute_parse_success), c.usable_attribute_count, g.attribute_enabled, g.tier, g.attribute_reasons.length ? g.attribute_reasons.join('; ') : '无'];
  })
);
const attributeTable = mdTable(
  ['语言', '属性', 'ICC(2,1)', 'Spearman ρ', '预期方向', '方向正确', '|ρ|≥0.30', '边界最大比例', '可用'],
  validationRows.map((r) => [
    r.language, r.attribute, f4(r.icc_2_1), f4(r.spearman_rho), r.expected_direction,
    r.direction_ok, r.abs_rho_ge_0_30, f4(r.boundary_max), r.attribute_usable
  ])
);
const directionTable = mdTable(
  ['属性', '预期方向（AI 更高为正）', '解释'],
  ATTRS.map((a) => [
    a, attrCfg.attribute_expected_direction[a],
    a === 'classical_naturalness' ? 'AI 文本应较不地道 → AI 得分更低'
      : a === 'modern_trace' ? '现代词汇/句法/格式痕迹 → AI 得分更高'
      : a === 'syntactic_regularity' ? 'AI 句法更规整 → AI 得分更高'
      : a === 'repetition' ? 'AI 更重复 → AI 得分更高'
      : a === 'rhetorical_naturalness' ? 'AI 修辞自然度更低 → AI 得分更低'
      : 'AI 全文风格更一致 → AI 得分更高'
  ])
);
const collinearity = pairRows.filter((r) => r.high_collinearity_ge_0_7);
const collinearityByLang = evaluated.map((l) => {
  const ps = pairRows.filter((r) => r.language === l).sort((a, b) => b.abs_rho - a.abs_rho);
  const top = ps[0];
  return `${l}：${ps.filter((r) => r.high_collinearity_ge_0_7).length}/15 对 |ρ|≥0.70，最高 ${top ? `${top.attribute_a}–${top.attribute_b} ρ=${f4(top.spearman_rho)}` : 'NA'}`;
});
const parseFailureRows = rows.filter((r) => !r.parsed?.ok);
const parseFailureText = parseFailureRows.length
  ? `- 解析失败：E5 有 ${parseFailureRows.length} 次调用解析失败（总调用 ${rows.length}，总解析成功率 ${pct(rows.filter((r) => r.parsed?.ok).length / rows.length)}）。失败集中在 ${new Set(parseFailureRows.map((r) => r.text_id)).size} 篇文本：模型输出了拼写错误的键名（如 \`syntactic_regularness\`），导致缺少完整六属性对象；这些文本由额外重试补到 2 个有效评分，主分析将其标记为 \`low_n\`，ICC 使用完整三次评分的文本。阈值仍为解析成功率 ≥95%。`
  : '- 解析失败：0 次。';

const report = [
  '# P6-E5 属性可行性验证报告',
  '',
  '## 1. 结论摘要',
  '',
  `- 评估语言：${evaluated.join('、')}；样本 ${entries.length} 篇训练文本（每语言 300 篇 = 150 HWT + 150 LGT），每篇 3 次 \`TP_ATTR\` 调用，共 ${rows.length.toLocaleString()} 次调用。`,
  `- \`attribute_enabled=true\`：${enabledAttrLangs.length ? enabledAttrLangs.join('、') : '无'}；\`attribute_enabled=false\`：${failedAttrLangs.length ? failedAttrLangs.join('、') : '无'}。`,
  `- Tier A：${evaluated.filter((l) => languageGate[l].tier === 'A').join('、') || '无'}；Tier B：${evaluated.filter((l) => languageGate[l].tier === 'B').join('、') || '无'}。Arabic 未进入 E5，仍为 Tier C。`,
  `- 属性门阈值与预期方向在 E5 前冻结于 \`p6/config/attribute_gate.json\`；未做 E5 后阈值调整。`,
  '',
  '## 2. 样本、prompt 与门控口径',
  '',
  `- 样本：\`p6/data/samples/sample_e5_gated.json\`，仅包含 G1 软标签通过且教师 macro-F1 ≥0.75 的语言；Arabic（Tier C）不在其中。`,
  `- 模型：\`${cfg.model}\`；prompt：\`${attrCfg.prompt_id}\`；temperature=${cfg.temperature}，top_p=${cfg.top_p}；响应需包含六个 0–100 整数属性。`,
  `- 重复次数：每篇 ${attrCfg.k_repeats} 次；阶段 token 上限 4M。`,
  '',
  '门控规则（冻结）：',
  '',
  '| 条件 | 阈值 |',
  '|---|---:|',
  `| 教师 macro-F1 前提 | ≥ ${attrCfg.thresholds.teacher_macro_f1_min} |`,
  `| 属性解析成功率 | ≥ ${attrCfg.thresholds.attribute_parse_success_min} |`,
  `| 单属性 ICC(2,1) | ≥ ${attrCfg.thresholds.icc_2_1_min} |`,
  `| |Spearman(均值, y_true)| | ≥ ${attrCfg.thresholds.abs_spearman_min} |`,
  `| 可用属性数 | ≥ ${attrCfg.thresholds.min_usable_attributes} |`,
  `| 严重边界集中 | max(0 比例, 100 比例) < ${attrCfg.thresholds.severe_boundary_fraction_max} |`,
  '',
  '属性方向定义（E5 前冻结）：',
  '',
  directionTable,
  '',
  '## 3. 调用可靠性与成本',
  '',
  costTable,
  '',
  parseFailureText,
  '',
  `- E5 token 消耗：**${totalTokensE5.toLocaleString()}** tokens；E5 后全部缓存累计（含探索、归档与 E4）${allCache.totalTokens.toLocaleString()} tokens。`,
  '',
  '## 4. 语言级属性门',
  '',
  languageGateTable,
  '',
  '## 5. 逐属性 ICC、Spearman 与边界效应',
  '',
  attributeTable,
  '',
  '说明：',
  '',
  '- ICC(2,1) 使用完整 3 次评分的文本；Chinese 有 1 篇 base 3 次全部解析失败、2 次重试成功，`n_valid=2`，不进入 complete-case ICC。',
  '- `边界最大比例` 取该语言该属性所有有效原始评分中 0 与 100 占比的较大值；`<0.90` 才通过，用于排除严重地板/天花板。',
  '- `|ρ|≥0.30` 与方向正确共同判定 Spearman；属性标签方向以 AI=1 为正，按冻结的预期方向判断。',
  '- 各属性均值、标准差、0/100 比例和完整原因见 `p6/analysis/attribute_validation.csv`。',
  '',
  '## 6. 属性间相关（共线性检查）',
  '',
  collinearityByLang.map((x) => `- ${x}`).join('\n'),
  '',
  '完整 45 对（3 语言 × 15 对）见 `p6/analysis/attribute_pairwise_correlation.csv`。',
  '',
  '## 7. 给 P5 的使用建议',
  '',
  enabledAttrLangs.length
    ? `- \`attribute_enabled=true\`：${enabledAttrLangs.join('、')}。P5 可仅在这些语言的 900 篇子集上训练/验证属性辅助头，并在独立验证集上评估；不得把同一 E5 子集同时当作最终独立评测。`
    : '- 本次没有语言通过属性门：全部 `attribute_enabled=false`。P5 主提交不应使用属性辅助监督，只能继续使用软标签；如做研究性消融，只能在 900 篇子集上并明确标记为未通过门控的探索结果，不得把同一 E5 子集同时当作最终独立评测。',
  '- `teacher_attributes.csv` 只覆盖这 900 篇训练子集，**不能**当成全训练集属性标注；P5 不能要求 P6 为其余文本补属性。',
  '- 属性分数均为 0–100 均值，另附每属性 `_sd`；`n_valid<3` 的记录标记 `low_n`，P5 可选择丢弃。',
  '',
  '## 8. 产物',
  '',
  '- `p6/teacher_attributes.csv`',
  '- `p6/analysis/attribute_validation.md`、`p6/analysis/attribute_validation.csv`、`p6/analysis/attribute_validation_full.json`',
  '- `p6/analysis/attribute_pairwise_correlation.csv`',
  '- 原始调用缓存：`p6/cache/E5/<language>.jsonl`（含完整 request/response/usage/raw_response）',
  ''
].join('\n');

fs.writeFileSync(path.join(P6, 'analysis', 'attribute_validation.md'), report + '\n');

// -------- synchronize E3 artifacts with the final gate --------
function updateValidationCsv() {
  const p = path.join(P6, 'teacher_validation.csv');
  if (!fs.existsSync(p)) return;
  const lines = fs.readFileSync(p, 'utf8').trimEnd().split('\n');
  const head = lines[0].split(',');
  const li = head.indexOf('language');
  const ai = head.indexOf('attribute_enabled');
  const si = head.indexOf('attribute_status');
  const ti = head.indexOf('tier');
  const ri = head.indexOf('reasons');
  if (li < 0 || ai < 0 || si < 0 || ti < 0 || ri < 0) return;
  for (let i = 1; i < lines.length; i++) {
    const cells = lines[i].split(',');
    if (cells.length !== head.length) continue;
    const lang = cells[li];
    const g = gate.languages[lang];
    if (!g) continue;
    cells[ai] = String(g.attribute_enabled);
    cells[si] = g.attribute_status;
    cells[ti] = g.tier;
    const rs = [...(g.reasons || []), ...((g.attribute_reasons || []).map((x) => 'attr: ' + x))];
    cells[ri] = rs.join('; ');
    lines[i] = cells.join(',');
  }
  fs.writeFileSync(p, lines.join('\n') + '\n');
}
function updatePredictionTiers() {
  const p = path.join(P6, 'teacher_val_predictions.csv');
  if (!fs.existsSync(p)) return;
  const lines = fs.readFileSync(p, 'utf8').trimEnd().split('\n');
  const head = lines[0].split(',');
  const li = head.indexOf('language');
  const ti = head.indexOf('gate_tier');
  if (li < 0 || ti < 0) return;
  for (let i = 1; i < lines.length; i++) {
    const cells = lines[i].split(',');
    if (cells.length !== head.length) continue;
    const g = gate.languages[cells[li]];
    if (!g) continue;
    cells[ti] = g.tier;
    lines[i] = cells.join(',');
  }
  fs.writeFileSync(p, lines.join('\n') + '\n');
}
function updateE3Report() {
  const p = path.join(P6, 'teacher_validation_report.md');
  if (!fs.existsSync(p)) return;
  let txt = fs.readFileSync(p, 'utf8');
  const lines = txt.split('\n');
  const out = [];
  let inSection7 = false;
  for (const line of lines) {
    if (line.startsWith('## 7. G1 逐语言判定')) { inSection7 = true; out.push(line); continue; }
    if (line.startsWith('## 8. ')) { inSection7 = false; out.push(line); continue; }
    if (line.startsWith('- 属性门尚未评估：')) {
      const attrEnabled = LANGS_ORDER.filter((l) => gate.languages[l]?.attribute_enabled);
      const attrFailed = LANGS_ORDER.filter((l) => gate.languages[l]?.attribute_status === 'failed');
      const tierA = LANGS_ORDER.filter((l) => gate.languages[l]?.tier === 'A');
      const tierB = LANGS_ORDER.filter((l) => gate.languages[l]?.tier === 'B');
      const tierC = LANGS_ORDER.filter((l) => gate.languages[l]?.tier === 'C');
      out.push(`- E5 属性验证：\`attribute_enabled=true\`：${attrEnabled.length ? attrEnabled.join('、') : '无'}；\`attribute_enabled=false\`：${attrFailed.length ? attrFailed.join('、') : '无'}（Arabic 未进入 E5，仍为 Tier C）。当前 Tier A：${tierA.length ? tierA.join('、') : '无'}；Tier B：${tierB.length ? tierB.join('、') : '无'}；Tier C：${tierC.length ? tierC.join('、') : '无'}。详见 \`p6/analysis/attribute_validation.md\`。`);
      continue;
    }
    if (inSection7 && line.startsWith('| ')) {
      const cells = line.split('|').slice(1, -1).map((s) => s.trim());
      if (cells.length === 6 && LANGS_ORDER.includes(cells[0])) {
        const g = gate.languages[cells[0]];
        const rs = [...(g.reasons || []), ...((g.attribute_reasons || []).map((x) => 'attr: ' + x))];
        out.push('| ' + [cells[0], String(g.soft_label_enabled), String(g.attribute_enabled), g.attribute_status, g.tier, rs.length ? rs.join('; ') : '无'].join(' | ') + ' |');
        continue;
      }
    }
    out.push(line);
  }
  txt = out.join('\n');
  const marker = '## 12. E5 属性验证更新';
  if (!txt.includes(marker)) {
    const note = '（本报告未使用测试集；未进行任何测试集统计或调参。）';
    const attrEnabled = LANGS_ORDER.filter((l) => gate.languages[l]?.attribute_enabled);
    const attrFailed = LANGS_ORDER.filter((l) => gate.languages[l]?.attribute_status === 'failed');
    const tierA = LANGS_ORDER.filter((l) => gate.languages[l]?.tier === 'A');
    const tierB = LANGS_ORDER.filter((l) => gate.languages[l]?.tier === 'B');
    const extra = [
      marker,
      '',
      `- E5 仅对 ${evaluated.join('、')} 执行 3 次/篇的 \`TP_ATTR\` 属性采样；Arabic 未进入 E5。`,
      `- \`attribute_enabled=true\`：${attrEnabled.length ? attrEnabled.join('、') : '无'}；\`attribute_enabled=false\`：${attrFailed.length ? attrFailed.join('、') : '无'}。`,
      `- 更新后的 Tier：Tier A = ${tierA.length ? tierA.join('、') : '无'}；Tier B = ${tierB.length ? tierB.join('、') : '无'}；Tier C = ${LANGS_ORDER.filter((l) => gate.languages[l]?.tier === 'C').join('、') || '无'}。`,
      '- 属性门阈值与预期方向在 E5 前冻结；逐属性 ICC、Spearman、边界比例和 0/100 检查见 `p6/analysis/attribute_validation.md` 与 `p6/analysis/attribute_validation.csv`。',
      '- `teacher_gate.json` 已更新；`teacher_val_predictions.csv` 与 `teacher_validation.csv` 的 gate tier/attribute 字段已同步。',
      ''
    ].join('\n');
    if (txt.includes(note)) txt = txt.replace(note, extra + '\n' + note);
    else txt += '\n' + extra;
  }
  fs.writeFileSync(p, txt);
}
updateValidationCsv();
updatePredictionTiers();
updateE3Report();

console.log(JSON.stringify({
  paths: {
    attributes: 'p6/teacher_attributes.csv',
    report: 'p6/analysis/attribute_validation.md',
    validation_csv: 'p6/analysis/attribute_validation.csv',
    pairwise: 'p6/analysis/attribute_pairwise_correlation.csv',
    full: 'p6/analysis/attribute_validation_full.json',
    gate: 'p6/teacher_gate.json'
  },
  e5_calls: rows.length,
  e5_texts: entries.length,
  e5_tokens: totalTokensE5,
  total_all_tokens: allCache.totalTokens,
  parse_by_language: parseByLang,
  attribute_enabled: enabledAttrLangs,
  attribute_failed: failedAttrLangs,
  languages: Object.fromEntries(evaluated.map((l) => [l, {
    attribute_enabled: languageGate[l].attribute_enabled,
    tier: languageGate[l].tier,
    usable_count: languageGate[l].attribute_checks.usable_attribute_count,
    usable_attributes: languageGate[l].attribute_checks.usable_attributes,
    reasons: languageGate[l].attribute_reasons
  }])),
  attribute_rows: validationRows
}, null, 2));
