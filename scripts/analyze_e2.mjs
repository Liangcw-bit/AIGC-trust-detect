import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { P6, CACHE_DIR, ensureDirs, loadPhaseCache } from './lib.mjs';
import { labelsToTextAgg, binaryMetrics, mean, round, quantile, toCsv } from './metrics.mjs';
ensureDirs();
const textMeta = new Map(fs.readFileSync(path.join(P6, 'data', 'texts.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l)).map((t) => [t.text_id, t]));
const dirs = fs.readdirSync(CACHE_DIR).filter((d) => d.startsWith('E2_dev__')).sort();
if (dirs.length < 2) throw new Error('need at least two E2 candidates');
const candidates = [];
for (const d of dirs) {
  const rows = loadPhaseCache(d);
  const agg = labelsToTextAgg(rows);
  for (const t of agg.values()) t.y_true = textMeta.get(t.text_id)?.y_true;
  const texts = [...agg.values()];
  const langs = [...new Set(rows.map((r) => r.language))].sort();
  const per = {}, langF1 = [];
  for (const lang of langs) {
    const tt = texts.filter((t) => t.language === lang);
    const m = binaryMetrics(tt.map((t) => Number(t.y_true)), tt.map((t) => t.majority));
    per[lang] = { ...m, mean_consistency: round(mean(tt.map((t) => t.majority_frac))), full_agree: round(tt.filter((t) => t.majority_frac === 1).length / tt.length) };
    langF1.push(m.macro_f1);
  }
  const overall = binaryMetrics(texts.map((t) => Number(t.y_true)), texts.map((t) => t.majority));
  candidates.push({
    dir: d, model: rows[0].model, prompt_id: rows[0].prompt_id, prompt_sha: rows[0].prompt_sha,
    texts: texts.length, calls: rows.length, parse_success: round(rows.filter((r) => r.parsed?.ok).length / rows.length),
    tokens: rows.reduce((s, r) => s + Number(r.accounted_tokens || 0), 0),
    mean_tokens_per_call: round(mean(rows.map((r) => Number(r.accounted_tokens || 0))), 2),
    avg_language_macro_f1: round(mean(langF1)),
    worst_language_macro_f1: round(Math.min(...langF1)),
    overall, per_language: per,
    consistency: { mean_majority: round(mean(texts.map((t) => t.majority_frac))), full_agree: round(texts.filter((t) => t.majority_frac === 1).length / texts.length) }
  });
  console.log('CANDIDATE', d, JSON.stringify({ prompt_id: rows[0].prompt_id, parse: candidates.at(-1).parse_success, tokens: candidates.at(-1).tokens, mean_tokens: candidates.at(-1).mean_tokens_per_call, avgL: candidates.at(-1).avg_language_macro_f1, worstL: candidates.at(-1).worst_language_macro_f1, overall_macro: overall.macro_f1, per: Object.fromEntries(langs.map((l) => [l, per[l].macro_f1])) }, null, 2));
}
const usable = candidates.filter((c) => c.parse_success >= 0.95);
if (!usable.length) throw new Error('no candidate passes parse success >= 0.95');
usable.sort((a, b) => {
  if (Math.abs(b.avg_language_macro_f1 - a.avg_language_macro_f1) > 0.01) return b.avg_language_macro_f1 - a.avg_language_macro_f1;
  if (Math.abs(b.worst_language_macro_f1 - a.worst_language_macro_f1) > 1e-9) return b.worst_language_macro_f1 - a.worst_language_macro_f1;
  if (a.mean_tokens_per_call !== b.mean_tokens_per_call) return a.mean_tokens_per_call - b.mean_tokens_per_call;
  return (a.prompt_id === 'TP0' ? -1 : 1);
});
const selected = usable[0];
const cfg = {
  schema: 'p6-teacher-config-v1',
  G0_status: 'allowed_offline_distill',
  model: selected.model,
  prompt_id: selected.prompt_id,
  prompt_sha: selected.prompt_sha,
  temperature: 0.7,
  top_p: 0.95,
  max_tokens: selected.prompt_id === 'TP_ATTR' ? 120 : 16,
  n: 1,
  stream: false,
  chat_template_kwargs: { enable_thinking: false },
  k_core: 10,
  max_extra_attempts: 2,
  parse_rules: 'single JSON object; label integer 0/1; attrs six integer 0-100 keys; no guessing',
  selection: {
    rule: 'exclude parse<0.95; maximize mean of per-language macro-F1; tie <=0.01 -> worst-language macro-F1; then lower mean tokens; then TP0',
    candidates: candidates.map((c) => ({ prompt_id: c.prompt_id, model: c.model, avg_language_macro_f1: c.avg_language_macro_f1, worst_language_macro_f1: c.worst_language_macro_f1, mean_tokens_per_call: c.mean_tokens_per_call, parse_success: c.parse_success })),
    selected: selected.prompt_id
  },
  frozen_at: new Date().toISOString(),
  frozen_note: 'Frozen before E3; no E3/test tuning.'
};
fs.writeFileSync(path.join(P6, 'config', 'teacher_config.json'), JSON.stringify(cfg, null, 2) + '\n');
const cols = ['dir', 'prompt_id', 'model', 'parse_success', 'mean_tokens_per_call', 'avg_language_macro_f1', 'worst_language_macro_f1', 'tokens', 'n'];
const csvRows = candidates.map((c) => ({ ...c, n: c.texts, ...Object.fromEntries(Object.entries(c.per_language).map(([l, m]) => ['macro_f1_' + l.replace(/[^A-Za-z0-9]+/g, '_'), m.macro_f1])) }));
fs.writeFileSync(path.join(P6, 'analysis', 'prompt_selection.csv'), toCsv(csvRows, cols));
fs.writeFileSync(path.join(P6, 'analysis', 'prompt_selection_full.json'), JSON.stringify({ candidates, selected: { dir: selected.dir, prompt_id: selected.prompt_id, model: selected.model } }, null, 2) + '\n');
console.log('SELECTED', selected.prompt_id, selected.model, 'avg', selected.avg_language_macro_f1, 'worst', selected.worst_language_macro_f1);
