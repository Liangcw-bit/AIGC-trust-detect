import fs from 'node:fs';
import path from 'node:path';

const ROOT = process.cwd();
const P6 = path.join(ROOT, 'p6');
const DATA = path.join(P6, 'data');
const OUT = path.join(DATA, 'samples');
const gate = JSON.parse(fs.readFileSync(path.join(P6, 'teacher_gate.json'), 'utf8'));
const enabled = gate.summary.E4_languages;
const attributePending = gate.summary.attribute_pending_languages;
if (!enabled.length) throw new Error('No G1 soft-label-enabled languages');

const texts = fs.readFileSync(path.join(DATA, 'texts.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
const trainRows = texts.filter((t) => t.split === 'train' && enabled.includes(t.language));
if (trainRows.length !== new Set(trainRows.map((t) => t.text_id)).size) throw new Error('duplicate E4 text_id');
if (trainRows.some((t) => t.split !== 'train')) throw new Error('non-train text in E4');

function counts(rows) {
  const c = {};
  for (const t of rows) {
    c[t.language] ??= { HWT: 0, LGT: 0 };
    c[t.language][t.side]++;
  }
  return c;
}
function slim(t) {
  return {
    text_id: t.text_id, group_id: t.group_id, language: t.language, split: t.split,
    side: t.side, y_true: t.y_true, n_chars: t.n_chars, record_ids: t.record_ids, text: t.text
  };
}

const e4 = trainRows.map(slim).sort((a, b) => {
  if (a.language !== b.language) return enabled.indexOf(a.language) - enabled.indexOf(b.language);
  return a.text_id.localeCompare(b.text_id);
});
const e4Meta = {
  phase: 'E4_teacher_train',
  seed: null,
  sampling: 'all split=train unique texts in G1 soft_label_enabled languages; one call set per unique text; no val/holdout/test',
  gate_source: 'p6/teacher_gate.json',
  enabled_languages: enabled,
  excluded_languages: gate.summary.soft_label_disabled_languages,
  counts: counts(e4)
};
fs.writeFileSync(path.join(OUT, 'sample_e4.json'), JSON.stringify({ ...e4Meta, n: e4.length, rows: e4 }, null, 2) + '\n');

// Conditional E5 attribute subset: only G1 soft-enabled languages whose macro-F1 >= 0.75.
const e5 = JSON.parse(fs.readFileSync(path.join(OUT, 'sample_e5.json'), 'utf8'));
const e5Gated = e5.rows.filter((t) => attributePending.includes(t.language));
if (e5Gated.some((t) => !attributePending.includes(t.language))) throw new Error('E5 gated language mismatch');
if (e5Gated.length !== new Set(e5Gated.map((t) => t.text_id)).size) throw new Error('duplicate E5 gated text_id');
const e5Meta = {
  phase: 'E5_attrs',
  seed: e5.seed,
  sampling: 'conditional E5: filter sample_e5.json to G1 soft_label_enabled languages with macro-F1 >= 0.75 attribute premise',
  gate_source: 'p6/teacher_gate.json',
  enabled_languages: attributePending,
  excluded_languages: e5.rows.length ? [...new Set(e5.rows.map((t) => t.language))].filter((l) => !attributePending.includes(l)) : [],
  counts: counts(e5Gated)
};
fs.writeFileSync(path.join(OUT, 'sample_e5_gated.json'), JSON.stringify({ ...e5Meta, n: e5Gated.length, rows: e5Gated }, null, 2) + '\n');

console.log(JSON.stringify({
  e4: { n: e4.length, counts: counts(e4), output: 'p6/data/samples/sample_e4.json' },
  e5_gated: { n: e5Gated.length, counts: counts(e5Gated), output: 'p6/data/samples/sample_e5_gated.json' }
}, null, 2));
