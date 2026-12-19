import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

const ROOT = process.cwd();
const DATA = path.join(ROOT, 'raw_data', '2_train.json');
const OUT = path.join(ROOT, 'data');
const SEED = 'p6-split-v1-2026';
fs.mkdirSync(OUT, { recursive: true });

const sha = (s) => crypto.createHash('sha256').update(s).digest('hex');
const norm = (s) => String(s).normalize('NFC').trim();
const sortKey = (salt, id) => sha(`${SEED}:${salt}:${id}`);

const raw = JSON.parse(fs.readFileSync(DATA, 'utf8'));
if (!Array.isArray(raw) || raw.length !== 20000) {
  throw new Error(`unexpected raw size: ${raw?.length}`);
}

// Validate official fields and collect groups.
const groups = new Map();
const allTexts = new Map();
for (const r of raw) {
  if (!r.id || !r.HWT || !r.LGT || !r.language) throw new Error('missing field at id ' + r.id);
  if (r.split !== 'train') throw new Error('official non-train split found: ' + r.split);
  const ht = sha(norm(r.HWT));
  const lt = sha(norm(r.LGT));
  if (!groups.has(ht)) {
    groups.set(ht, { group_id: ht, language: r.language, hwt_text: norm(r.HWT), record_ids: [], lgt: [] });
  }
  const g = groups.get(ht);
  g.record_ids.push(String(r.id));
  g.lgt.push({ text_id: lt, text: norm(r.LGT), record_id: String(r.id) });
  if (!allTexts.has(ht)) allTexts.set(ht, { text_id: ht, text: norm(r.HWT), side: 'HWT', y_true: 0, language: r.language, group_id: ht, record_ids: [] });
  allTexts.get(ht).record_ids.push(String(r.id));
  if (!allTexts.has(lt)) allTexts.set(lt, { text_id: lt, text: norm(r.LGT), side: 'LGT', y_true: 1, language: r.language, group_id: ht, record_ids: [String(r.id)] });
  else allTexts.get(lt).record_ids.push(String(r.id));
}
for (const g of groups.values()) {
  if (g.lgt.length !== 5) throw new Error('group LGT count != 5: ' + g.group_id);
}
const hwtTexts = [...groups.values()];
const langs = [...new Set(hwtTexts.map((g) => g.language))].sort();

// Group-level 70/15/15 split, stratified by language.
const countsByLang = {};
for (const lang of langs) {
  const gs = hwtTexts.filter((g) => g.language === lang)
    .sort((a, b) => sortKey('split', a.group_id).localeCompare(sortKey('split', b.group_id)));
  const n = gs.length;
  const nTrain = Math.floor(n * 0.70);
  const nVal = Math.floor(n * 0.15);
  gs.forEach((g, i) => { g.split = i < nTrain ? 'train' : i < nTrain + nVal ? 'val' : 'holdout'; });
  countsByLang[lang] = gs.reduce((acc, g) => { acc[g.split] = (acc[g.split] || 0) + 1; return acc; }, {});
}

// Materialize unique texts with group split.
const texts = [...allTexts.values()].map((t) => {
  const g = groups.get(t.group_id);
  return {
    text_id: t.text_id,
    group_id: t.group_id,
    language: t.language,
    split: g.split,
    side: t.side,
    y_true: t.y_true,
    text: t.text,
    n_chars: [...t.text].length,
    record_ids: t.record_ids
  };
}).sort((a, b) => a.language.localeCompare(b.language) || a.side.localeCompare(b.side) || a.text_id.localeCompare(b.text_id));

// Invariants.
const ids = new Set();
for (const t of texts) {
  if (ids.has(t.text_id)) throw new Error('duplicate text_id ' + t.text_id);
  ids.add(t.text_id);
}
for (const t of texts) {
  if (t.side === 'HWT' && t.text_id !== t.group_id) throw new Error('HWT text/group id mismatch');
  if (t.side === 'LGT' && t.group_id === t.text_id) throw new Error('LGT group equals itself');
}

const splitSummary = {};
for (const t of texts) {
  splitSummary[t.split] ??= { texts: 0, HWT: 0, LGT: 0, languages: {} };
  splitSummary[t.split].texts++;
  splitSummary[t.split][t.side]++;
  splitSummary[t.split].languages[t.language] ??= { HWT: 0, LGT: 0 };
  splitSummary[t.split].languages[t.language][t.side]++;
}

const split = {
  schema: 'p6-local-split-v1',
  note: 'Official 2_train.json has split=train only. This is a local HWT-group split for development; never use test data.',
  seed: SEED,
  source_file: 'raw_data/2_train.json',
  method: 'group-level 70/15/15 stratified by language; groups ordered by sha256(seed:split:group_id)',
  normalization: 'Unicode NFC + trim; text_id = sha256(normalized text)',
  unique_hwt: groups.size,
  unique_texts: texts.length,
  raw_pairs: raw.length,
  groups_by_language: countsByLang,
  split_summary: splitSummary,
  language_note: 'Official data field uses "Arabic"; Task 2 prose calls it "Old Arabic".'
};
fs.writeFileSync(path.join(OUT, 'split.json'), JSON.stringify(split, null, 2) + '\n');
fs.writeFileSync(path.join(OUT, 'texts.jsonl'), texts.map((t) => JSON.stringify(t)).join('\n') + '\n');
fs.writeFileSync(path.join(OUT, 'groups.jsonl'), hwtTexts.map((g) => JSON.stringify({ group_id: g.group_id, language: g.language, split: g.split, hwt_text_id: g.group_id, record_ids: g.record_ids, lgt_text_ids: g.lgt.map((x) => x.text_id) })).join('\n') + '\n');
console.log(JSON.stringify({ counts: splitSummary, groups: countsByLang, uniqueTexts: texts.length }, null, 2));
