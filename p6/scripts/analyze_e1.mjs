import fs from 'node:fs';
import path from 'node:path';
import { P6, loadPhaseCache, ensureDirs, sha256 } from './lib.mjs';
import { labelsToTextAgg, binaryMetrics, mean, round, quantile, toCsv } from './metrics.mjs';
ensureDirs();

const rows = loadPhaseCache('E1_pilot');
if (!rows.length) throw new Error('E1_pilot cache empty');
const textMeta = new Map(fs.readFileSync(path.join(P6, 'data', 'texts.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l)).map((t) => [t.text_id, t]));
const agg = labelsToTextAgg(rows);
for (const t of agg.values()) t.y_true = textMeta.get(t.text_id)?.y_true;
const texts = [...agg.values()];
const langs = [...new Set(rows.map((r) => r.language))].sort();

const tokenStats = (rs) => {
  const a = rs.map((r) => Number(r.accounted_tokens || 0)).filter((x) => x > 0);
  return { n: a.length, mean: round(mean(a), 2), p50: round(quantile(a, 0.5), 2), p95: round(quantile(a, 0.95), 2), max: Math.max(...a) };
};
const perLang = {};
for (const lang of langs) {
  const rr = rows.filter((r) => r.language === lang);
  const tt = texts.filter((t) => t.language === lang);
  const y = tt.map((t) => Number(t.y_true));
  const pred = tt.map((t) => t.majority);
  perLang[lang] = {
    texts: tt.length, calls: rr.length,
    ...binaryMetrics(y, pred),
    macro_f1_ci: null,
    mean_majority_frac: round(mean(tt.map((t) => t.majority_frac))),
    full_agreement_frac: round(tt.filter((t) => t.majority_frac === 1).length / tt.length),
    mean_entropy: round(mean(tt.map((t) => t.entropy))),
    parse_success_rate: round(rr.filter((r) => r.parsed?.ok).length / rr.length),
    token: tokenStats(rr),
    latency_ms_mean: round(mean(rr.map((r) => r.latency_ms).filter((x) => x != null)), 1),
    latency_ms_p95: round(quantile(rr.map((r) => r.latency_ms).filter((x) => x != null), 0.95), 1)
  };
}
const overall = binaryMetrics(texts.map((t) => Number(t.y_true)), texts.map((t) => t.majority));
const T = mean(rows.map((r) => Number(r.accounted_tokens || 0)));
const r = 0.15;
const kMax = Math.floor(120000000 / (16800 * T * (1 + r)));
const kCore = Math.min(10, kMax);
const report = {
  schema: 'p6-pilot-report-v1',
  phase: 'E1_pilot',
  model: 'deepseek-v4.1-flash',
  prompt_id: 'TP0',
  prompt_sha: rows[0].prompt_sha,
  api_mode: 'chat_template_kwargs.enable_thinking=false',
  sample: '200 train texts = 25 HWT + 25 LGT per language; 5 calls each',
  note: 'Local training-split pilot; descriptive only, not the final teacher validation.',
  overall,
  per_language: perLang,
  consistency: {
    mean_majority_fraction: round(mean(texts.map((t) => t.majority_frac))),
    full_agreement_fraction: round(texts.filter((t) => t.majority_frac === 1).length / texts.length),
    mean_normalized_entropy: round(mean(texts.map((t) => t.entropy)))
  },
  parse_failure_rate: round(rows.filter((r) => !r.parsed?.ok).length / rows.length),
  transport_failure_rate: round(rows.filter((r) => r.http_status !== 200).length / rows.length),
  token_stats: tokenStats(rows),
  T_mean: round(T, 2),
  T_p50: round(quantile(rows.map((r) => r.accounted_tokens), 0.5), 2),
  T_p95: round(quantile(rows.map((r) => r.accounted_tokens), 0.95), 2),
  dynamic_k: { C_core: 120000000, N_core: 16800, r, k_max: kMax, k_core: kCore },
  projected_E4_tokens: Math.round(16800 * kCore * T * (1 + r)),
  budget_note: 'Prior failed model-probe caches are retained for audit but excluded from this clean pilot; they still count toward the 150M hard total.'
};
fs.writeFileSync(path.join(P6, 'analysis', 'pilot_report.json'), JSON.stringify(report, null, 2) + '\n');
const csvRows = langs.map((lang) => ({ language: lang, ...perLang[lang], token: JSON.stringify(perLang[lang].token) }));
fs.writeFileSync(path.join(P6, 'analysis', 'pilot_metrics.csv'), toCsv(csvRows, ['language', 'texts', 'calls', 'macro_f1', 'accuracy', 'precision_1', 'recall_1', 'f1_1', 'precision_0', 'recall_0', 'f1_0', 'balanced_accuracy', 'mean_majority_frac', 'full_agreement_frac', 'mean_entropy', 'parse_success_rate', 'token', 'latency_ms_mean', 'latency_ms_p95']));
console.log(JSON.stringify({ overall, consistency: report.consistency, token_stats: report.token_stats, T_mean: report.T_mean, dynamic_k: report.dynamic_k, projected_E4_tokens: report.projected_E4_tokens, per_language: perLang }, null, 2));
