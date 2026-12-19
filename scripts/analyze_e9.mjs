import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import readline from 'node:readline';
import { ROOT, P6, CACHE_DIR, AUDIT_DIR, ensureDirs, promptPayload } from './lib.mjs';
import { csvEscape, round, toCsv } from './metrics.mjs';

ensureDirs();
const FORCE = process.argv.includes('--force');
const HARD_CAP = 150000000;
const RESERVE = 7500000;
const STAGE_CAPS = { E1: 2500000, E2: 6000000, E3: 10000000, E4: 120000000, E5: 4000000 };
const LANGS = ['Ancient Greek', 'Arabic', 'Classical Chinese', 'Latin'];

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

// ============================================================
// 0. Frozen metadata
// ============================================================
const gate = JSON.parse(fs.readFileSync(path.join(P6, 'teacher_gate.json'), 'utf8'));
const config = JSON.parse(fs.readFileSync(path.join(P6, 'config', 'teacher_config.json'), 'utf8'));
const enabledLangs = gate.summary.soft_label_enabled_languages || [];
const E4_LANGS = gate.summary.E4_languages || enabledLangs;
const enabledSet = new Set(enabledLangs);

const textMeta = new Map();
const textSplitCounts = {};
{
  const rl = readline.createInterface({ input: fs.createReadStream(path.join(P6, 'data', 'texts.jsonl'), 'utf8'), crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line.trim()) continue;
    const t = JSON.parse(line);
    if (textMeta.has(t.text_id)) throw new Error(`duplicate text_id in texts.jsonl: ${t.text_id}`);
    textMeta.set(t.text_id, {
      split: t.split, language: t.language, group_id: t.group_id,
      y_true: Number(t.y_true), side: t.side
    });
    textSplitCounts[t.split] = (textSplitCounts[t.split] || 0) + 1;
  }
}
assert(textSplitCounts.train === 16800 && textSplitCounts.val === 3600 && textSplitCounts.holdout === 3600,
  `unexpected texts.jsonl split counts: ${JSON.stringify(textSplitCounts)}`);
assert(!textSplitCounts.test, 'texts.jsonl unexpectedly contains test split');

const softLines = fs.readFileSync(path.join(P6, 'teacher_soft_labels.csv'), 'utf8').trimEnd().split('\n');
assert(softLines.length === 12601, `teacher_soft_labels.csv lines=${softLines.length}, expected 12601 (header + 12600)`);
const softIds = new Set(softLines.slice(1).map((l) => l.split(',')[0]));
assert(softIds.size === 12600, `teacher_soft_labels unique ids=${softIds.size}, expected 12600`);

const expectedPromptSha = {
  TP0: new Set(LANGS.map((l) => promptPayload('TP0', '', l).prompt_sha)),
  TP1: new Set(LANGS.map((l) => promptPayload('TP1', '', l).prompt_sha)),
  TP_ATTR: new Set(LANGS.map((l) => promptPayload('TP_ATTR', '', l).prompt_sha))
};
const tp1ByLang = Object.fromEntries(LANGS.map((l) => [l, promptPayload('TP1', '', l).prompt_sha]));
const attrByLang = Object.fromEntries(LANGS.map((l) => [l, promptPayload('TP_ATTR', '', l).prompt_sha]));
assert(tp1ByLang['Ancient Greek'] === config.prompt_sha_by_language['Ancient Greek'], 'frozen TP1 sha mismatch for Greek');
for (const l of LANGS) {
  assert(tp1ByLang[l] === config.prompt_sha_by_language[l], `frozen TP1 sha mismatch in teacher_config for ${l}`);
}

// ============================================================
// 1. Cache source files and merged teacher_cache.jsonl
// ============================================================
const cacheDirs = fs.readdirSync(CACHE_DIR, { withFileTypes: true })
  .filter((d) => d.isDirectory()).map((d) => d.name).sort();
const sourceFiles = [];
for (const dir of cacheDirs) {
  const files = fs.readdirSync(path.join(CACHE_DIR, dir)).filter((f) => f.endsWith('.jsonl')).sort();
  for (const f of files) {
    const full = path.join(CACHE_DIR, dir, f);
    sourceFiles.push({ cacheDir: dir, file: f, full, rel: path.relative(P6, full).replaceAll('\\', '/') });
  }
}
assert(sourceFiles.length === 32, `cache shards=${sourceFiles.length}, expected 32`);
const mergedExpectedBytes = sourceFiles.reduce((s, x) => s + fs.statSync(x.full).size, 0);

function logicalPhaseOf(cacheDir) {
  const m = /^E(\d+)(?!\d)/.exec(cacheDir);
  if (!m) throw new Error(`cannot infer logical phase from cache dir: ${cacheDir}`);
  return 'E' + Number(m[1]);
}

function concatenateRaw(files, dest) {
  const tmp = dest + '.tmp';
  const outFd = fs.openSync(tmp, 'w');
  const buf = Buffer.allocUnsafe(8 * 1024 * 1024);
  try {
    for (const src of files) {
      const inFd = fs.openSync(src.full, 'r');
      try {
        while (true) {
          const n = fs.readSync(inFd, buf, 0, buf.length, null);
          if (n <= 0) break;
          let off = 0;
          while (off < n) off += fs.writeSync(outFd, buf, off, n - off);
        }
      } finally {
        fs.closeSync(inFd);
      }
    }
  } finally {
    fs.closeSync(outFd);
  }
  if (fs.existsSync(dest)) fs.unlinkSync(dest);
  fs.renameSync(tmp, dest);
}

function countLinesStream(file) {
  const fd = fs.openSync(file, 'r');
  const buf = Buffer.allocUnsafe(8 * 1024 * 1024);
  let lines = 0, bytes = 0, last = null;
  try {
    while (true) {
      const n = fs.readSync(fd, buf, 0, buf.length, null);
      if (n <= 0) break;
      bytes += n;
      last = buf[n - 1];
      let idx = 0;
      while (true) {
        idx = buf.subarray(0, n).indexOf(10, idx);
        if (idx === -1) break;
        lines++;
        idx++;
      }
    }
  } finally {
    fs.closeSync(fd);
  }
  if (bytes > 0 && last !== 10) lines++;
  return { bytes, lines };
}

const mergedPath = path.join(AUDIT_DIR, 'teacher_cache.jsonl');
const mergedWasValid = fs.existsSync(mergedPath) && fs.statSync(mergedPath).size === mergedExpectedBytes;
let mergedBuilt = false;
if (FORCE || !mergedWasValid) {
  concatenateRaw(sourceFiles, mergedPath);
  mergedBuilt = true;
}
const mergedBytes = fs.statSync(mergedPath).size;
assert(mergedBytes === mergedExpectedBytes, `merged cache bytes=${mergedBytes}, expected ${mergedExpectedBytes}`);

// ============================================================
// 2. Validate every cache row and build token_ledger.csv
// ============================================================
const LEDGER_COLS = [
  'line_no', 'cache_dir', 'cache_file', 'logical_phase', 'recorded_phase', 'run_id',
  'purpose', 'task_kind', 'text_id', 'group_id', 'language', 'split', 'side', 'y_true',
  'prompt_id', 'prompt_sha', 'model', 'requested_model', 'returned_model',
  'sample_idx', 'attempt_kind', 'retry_of', 'temperature', 'top_p', 'max_tokens',
  'prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'total_tokens',
  'accounted_tokens', 'usage_estimated', 'status', 'http_status', 'finish_reason',
  'parse_ok', 'parse_reason', 'error', 'latency_ms', 'transport_attempts', 'created_at'
];
const REQUIRED_CACHE_FIELDS = [
  'schema', 'run_id', 'phase', 'purpose', 'task_kind', 'text_id', 'language', 'split',
  'model', 'prompt_id', 'prompt_sha', 'sample_idx', 'attempt_kind', 'request',
  'response_text', 'raw_response', 'usage', 'accounted_tokens', 'http_status', 'created_at'
];
const ALLOWED_REQUEST_KEYS = new Set([
  'model', 'messages', 'temperature', 'top_p', 'max_tokens', 'n', 'stream',
  'chat_template_kwargs', 'enable_thinking'
]);
const REQUIRED_REQUEST_KEYS = ['messages', 'model'];
const phases = ['E1', 'E2', 'E3', 'E4', 'E5'];

function emptyPhase() {
  return {
    calls: 0, tokens: 0, promptTokens: 0, completionTokens: 0, reasoningTokens: 0,
    parseOk: 0, parseFailed: 0, httpErrors: 0, errorRows: 0, emptyResp: 0,
    parseReasons: {}, finishReasons: {}, promptIds: {}, promptShas: {}, models: {},
    requestedModels: {}, returnedModels: {}, temperatures: {}, topPs: {}, maxTokens: {},
    splits: {}, languages: {}
  };
}
const stats = {
  totalCalls: 0, totalTokens: 0, totalPrompt: 0, totalCompletion: 0, totalReasoning: 0, totalAccounted: 0,
  parseOk: 0, parseFailed: 0, httpErrors: 0, errorRows: 0, emptyResp: 0, rawRespMissing: 0, requestMissing: 0,
  missingUsage: 0, accountedMismatch: 0, usageEstimatedRows: 0,
  schemaBad: 0, badPromptShaFormat: 0, purposeMissing: 0,
  missingFieldCounts: {}, unexpectedRequestKeys: {}, messagesBad: 0, messagesCountBad: 0,
  requestModelMismatch: 0, toolsParams: 0, requestKeyMissing: {},
  missingTextIds: 0, splitMismatch: 0, languageMismatch: 0, yTrueMismatch: 0, sideMismatch: 0,
  holdoutRows: 0, testRows: 0, minCreatedAt: null, maxCreatedAt: null,
  promptShaMismatchByPhase: { E2: 0, E3: 0, E4: 0, E5: 0 },
  promptIdMismatchByPhase: { E2: 0, E3: 0, E4: 0, E5: 0 },
  byPhase: Object.fromEntries(phases.map((p) => [p, emptyPhase()])),
  byDir: {}, byPurpose: {}, phaseTextIds: Object.fromEntries(phases.map((p) => [p, new Set()])),
  e4Samples: new Map(), e3Samples: new Map(), mergedExpectedRows: 0,
  cacheDirToPhase: {}, parseFailureRowsSample: []
};

function incMap(obj, key) { obj[key] = (obj[key] || 0) + 1; }
function bump(obj, key, n = 1) { obj[key] = (obj[key] || 0) + n; }

const ledgerPath = path.join(AUDIT_DIR, 'token_ledger.csv');
const ledgerFd = fs.openSync(ledgerPath, 'w');
let ledgerBuf = [];
let ledgerBufRows = 0;
function flushLedger() {
  if (ledgerBuf.length) {
    fs.writeSync(ledgerFd, ledgerBuf.join(''));
    ledgerBuf = [];
    ledgerBufRows = 0;
  }
}
fs.writeSync(ledgerFd, LEDGER_COLS.join(',') + '\n');

let lineNo = 0;
let parseFailSampleSeen = 0;
for (const src of sourceFiles) {
  const lp = logicalPhaseOf(src.cacheDir);
  stats.cacheDirToPhase[src.cacheDir] = lp;
  const ph = stats.byPhase[lp];
  const rl = readline.createInterface({ input: fs.createReadStream(src.full, 'utf8'), crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line.trim()) throw new Error(`unexpected blank line in cache (${src.rel}), would break merged/ledger alignment`);
    lineNo++;
    let o;
    try { o = JSON.parse(line); } catch (e) {
      throw new Error(`invalid JSON in ${src.rel} line ${lineNo}: ${e.message}`);
    }

    // ---- structural schema checks ----
    if (o.schema !== 'p6-call-v1') stats.schemaBad++;
    for (const k of REQUIRED_CACHE_FIELDS) {
      if (o[k] === undefined || o[k] === null) incrementMissing(k);
    }
    if (!o.purpose) stats.purposeMissing++;
    const promptShaOk = typeof o.prompt_sha === 'string' && /^[0-9a-f]{64}$/.test(o.prompt_sha);
    if (!promptShaOk) stats.badPromptShaFormat++;
    if (!o.request) stats.requestMissing++;
    let reqMessageOk = true, reqMessageCountOk = true;
    if (o.request) {
      for (const k of Object.keys(o.request)) {
        if (!ALLOWED_REQUEST_KEYS.has(k)) incMap(stats.unexpectedRequestKeys, k);
      }
      for (const k of REQUIRED_REQUEST_KEYS) {
        if (o.request[k] === undefined || o.request[k] === null) incrementRequestMissing(k);
      }
      if (o.request.model !== o.model) stats.requestModelMismatch++;
      if (o.request.messages === undefined || !Array.isArray(o.request.messages)) {
        reqMessageCountOk = false; reqMessageOk = false;
      } else {
        reqMessageCountOk = o.request.messages.length === 2;
        reqMessageOk = o.request.messages.length === 2 &&
          o.request.messages[0]?.role === 'system' && o.request.messages[1]?.role === 'user' &&
          typeof o.request.messages[0]?.content === 'string' && typeof o.request.messages[1]?.content === 'string';
        if (o.request.tools !== undefined || o.request.tool_choice !== undefined || o.request.functions !== undefined) {
          stats.toolsParams++;
        }
      }
    } else {
      reqMessageOk = false; reqMessageCountOk = false;
    }
    if (!reqMessageOk) stats.messagesBad++;
    if (!reqMessageCountOk) stats.messagesCountBad++;

    // ---- response / usage ----
    const parsedOk = Boolean(o.parsed?.ok);
    if (parsedOk) stats.parseOk++; else stats.parseFailed++;
    if (o.http_status !== 200) stats.httpErrors++;
    if (o.error) stats.errorRows++;
    const emptyResp = !o.response_text || !String(o.response_text).trim();
    if (emptyResp) stats.emptyResp++;
    if (!o.raw_response) stats.rawRespMissing++;
    const usage = o.usage;
    const totalTokens = usage && typeof usage.total_tokens === 'number' ? usage.total_tokens : null;
    const promptTokens = usage && typeof usage.prompt_tokens === 'number' ? usage.prompt_tokens : null;
    const completionTokens = usage && typeof usage.completion_tokens === 'number' ? usage.completion_tokens : null;
    const reasoningTokens = usage?.completion_tokens_details?.reasoning_tokens;
    if (totalTokens == null) {
      stats.missingUsage = (stats.missingUsage || 0) + 1;
    } else {
      stats.totalTokens += totalTokens;
    }
    if (promptTokens != null) stats.totalPrompt += promptTokens;
    if (completionTokens != null) stats.totalCompletion += completionTokens;
    if (typeof reasoningTokens === 'number') stats.totalReasoning += reasoningTokens;
    stats.totalAccounted += Number(o.accounted_tokens || 0);
    if (totalTokens == null || Number(o.accounted_tokens) !== totalTokens) {
      stats.accountedMismatch = (stats.accountedMismatch || 0) + 1;
    }
    stats.usageEstimatedRows = (stats.usageEstimatedRows || 0) + (o.usage_estimated ? 1 : 0);

    // ---- text / split grounding ----
    const meta = textMeta.get(o.text_id);
    if (!meta) {
      stats.missingTextIds++;
    } else {
      if (o.split !== meta.split) stats.splitMismatch++;
      if (o.language !== meta.language) stats.languageMismatch++;
      if (o.y_true !== undefined && o.y_true !== null && o.y_true !== '' && Number(o.y_true) !== meta.y_true) stats.yTrueMismatch++;
      if (o.side !== undefined && o.side !== null && o.side !== '' && String(o.side) !== meta.side) stats.sideMismatch++;
    }
    const split = o.split ?? meta?.split ?? 'MISSING';
    if (split === 'holdout' || meta?.split === 'holdout') stats.holdoutRows++;
    if (split === 'test') stats.testRows++;
    stats.phaseTextIds[lp].add(o.text_id);

    // ---- phase and directory aggregates ----
    ph.calls++;
    if (totalTokens != null) ph.tokens += totalTokens;
    if (promptTokens != null) ph.promptTokens += promptTokens;
    if (completionTokens != null) ph.completionTokens += completionTokens;
    if (typeof reasoningTokens === 'number') ph.reasoningTokens += reasoningTokens;
    if (parsedOk) ph.parseOk++; else {
      ph.parseFailed++;
      incMap(ph.parseReasons, o.parsed?.reason || 'unknown');
      if (parseFailSampleSeen < 10) {
        stats.parseFailureRowsSample.push({
          phase: lp, cache_file: src.rel, text_id: o.text_id, sample_idx: o.sample_idx,
          purpose: o.purpose, reason: o.parsed?.reason || 'unknown', http_status: o.http_status,
          empty_response_text: emptyResp, finish_reason: o.finish_reason
        });
        parseFailSampleSeen++;
      }
    }
    if (o.http_status !== 200) ph.httpErrors++;
    if (o.error) ph.errorRows++;
    if (emptyResp) ph.emptyResp++;
    incMap(ph.finishReasons, String(o.finish_reason));
    incMap(ph.promptIds, String(o.prompt_id));
    incMap(ph.promptShas, String(o.prompt_sha));
    incMap(ph.models, String(o.model));
    incMap(ph.requestedModels, String(o.requested_model));
    incMap(ph.returnedModels, String(o.returned_model));
    incMap(ph.temperatures, String(o.temperature));
    incMap(ph.topPs, String(o.top_p));
    incMap(ph.maxTokens, String(o.max_tokens));
    incMap(ph.splits, String(split));
    incMap(ph.languages, String(o.language));

    if (!stats.byDir[src.cacheDir]) {
      stats.byDir[src.cacheDir] = {
        logical_phase: lp, calls: 0, tokens: 0, parseOk: 0, parseFailed: 0, httpErrors: 0,
        purposes: {}, promptIds: {}, shards: []
      };
    }
    const bd = stats.byDir[src.cacheDir];
    if (!bd.shards.includes(src.file)) bd.shards.push(src.file);
    bd.calls++;
    if (totalTokens != null) bd.tokens += totalTokens;
    if (parsedOk) bd.parseOk++; else bd.parseFailed++;
    if (o.http_status !== 200) bd.httpErrors++;
    incMap(bd.purposes, String(o.purpose));
    incMap(bd.promptIds, String(o.prompt_id));

    if (!stats.byPurpose[o.purpose]) stats.byPurpose[o.purpose] = { calls: 0, tokens: 0, parseOk: 0, parseFailed: 0 };
    const bp = stats.byPurpose[o.purpose];
    bp.calls++;
    if (totalTokens != null) bp.tokens += totalTokens;
    if (parsedOk) bp.parseOk++; else bp.parseFailed++;

    if (o.created_at) {
      if (stats.minCreatedAt == null || o.created_at < stats.minCreatedAt) stats.minCreatedAt = o.created_at;
      if (stats.maxCreatedAt == null || o.created_at > stats.maxCreatedAt) stats.maxCreatedAt = o.created_at;
    }

    // ---- E4 / E3 sample-index completeness ----
    if (lp === 'E4') {
      if (!stats.e4Samples.has(o.text_id)) stats.e4Samples.set(o.text_id, new Set());
      stats.e4Samples.get(o.text_id).add(Number(o.sample_idx));
    }
    if (lp === 'E3') {
      if (!stats.e3Samples.has(o.text_id)) stats.e3Samples.set(o.text_id, new Set());
      stats.e3Samples.get(o.text_id).add(Number(o.sample_idx));
    }

    // ---- final-phase prompt hash / id checks ----
    if (lp === 'E2') {
      const expId = o.prompt_id;
      if (!['TP0', 'TP1'].includes(expId)) stats.promptIdMismatchByPhase.E2++;
      const expSha = expId === 'TP0' ? [...expectedPromptSha.TP0][0] : expId === 'TP1' ? tp1ByLang[o.language] : null;
      if (o.prompt_sha !== expSha) stats.promptShaMismatchByPhase.E2++;
    } else if (lp === 'E3' || lp === 'E4') {
      if (o.prompt_id !== 'TP1') stats.promptIdMismatchByPhase[lp]++;
      if (o.prompt_sha !== tp1ByLang[o.language]) stats.promptShaMismatchByPhase[lp]++;
    } else if (lp === 'E5') {
      if (o.prompt_id !== 'TP_ATTR') stats.promptIdMismatchByPhase.E5++;
      if (o.prompt_sha !== attrByLang[o.language]) stats.promptShaMismatchByPhase.E5++;
    }

    // ---- ledger row ----
    const status = (o.http_status !== 200 || o.error) ? 'http_error' : (parsedOk ? 'ok' : 'parse_failed');
    const row = {
      line_no: lineNo,
      cache_dir: src.cacheDir,
      cache_file: src.rel,
      logical_phase: lp,
      recorded_phase: o.phase ?? '',
      run_id: o.run_id ?? '',
      purpose: o.purpose ?? '',
      task_kind: o.task_kind ?? '',
      text_id: o.text_id ?? '',
      group_id: o.group_id ?? '',
      language: o.language ?? '',
      split: split,
      side: o.side ?? '',
      y_true: (o.y_true === undefined || o.y_true === null) ? '' : o.y_true,
      prompt_id: o.prompt_id ?? '',
      prompt_sha: o.prompt_sha ?? '',
      model: o.model ?? '',
      requested_model: o.requested_model ?? '',
      returned_model: o.returned_model ?? '',
      sample_idx: o.sample_idx ?? '',
      attempt_kind: o.attempt_kind ?? '',
      retry_of: '',
      temperature: o.temperature ?? '',
      top_p: o.top_p ?? '',
      max_tokens: o.max_tokens ?? '',
      prompt_tokens: promptTokens ?? '',
      completion_tokens: completionTokens ?? '',
      reasoning_tokens: (typeof reasoningTokens === 'number') ? reasoningTokens : '',
      total_tokens: totalTokens ?? '',
      accounted_tokens: o.accounted_tokens ?? '',
      usage_estimated: Boolean(o.usage_estimated),
      status,
      http_status: o.http_status ?? '',
      finish_reason: o.finish_reason ?? '',
      parse_ok: parsedOk,
      parse_reason: o.parsed?.reason ?? '',
      error: o.error ?? '',
      latency_ms: o.latency_ms ?? '',
      transport_attempts: o.transport_attempts ?? '',
      created_at: o.created_at ?? ''
    };
    ledgerBuf.push(LEDGER_COLS.map((c) => csvEscape(row[c])).join(',') + '\n');
    ledgerBufRows++;
    if (ledgerBufRows >= 1000) flushLedger();
  }
  rl.close();
}
flushLedger();
fs.closeSync(ledgerFd);

function incrementMissing(k) { incMap(stats.missingFieldCounts, k); }
function incrementRequestMissing(k) { incMap(stats.requestKeyMissing, k); }

stats.mergedExpectedRows = lineNo;
const missingFieldTotal = Object.values(stats.missingFieldCounts).reduce((s, x) => s + x, 0);
const missingReqTotal = Object.values(stats.requestKeyMissing).reduce((s, x) => s + x, 0);
const unexpectedReqTotal = Object.values(stats.unexpectedRequestKeys).reduce((s, x) => s + x, 0);
stats.totalCalls = lineNo;
assert(lineNo === 147207, `ledger rows=${lineNo}, expected 147207`);
assert(stats.totalTokens === 73890041, `total tokens=${stats.totalTokens}, expected 73890041`);
assert(stats.totalAccounted === 73890041, `total accounted tokens=${stats.totalAccounted}, expected 73890041`);
assert(missingFieldTotal === 0, `cache rows missing required fields: ${JSON.stringify(stats.missingFieldCounts)}`);
assert(stats.schemaBad === 0, `cache schema mismatches=${stats.schemaBad}`);
assert(stats.requestMissing === 0 && stats.rawRespMissing === 0, `request/raw_response missing: request=${stats.requestMissing}, raw=${stats.rawRespMissing}`);
assert(stats.badPromptShaFormat === 0 && stats.purposeMissing === 0, 'bad prompt_sha format or missing purpose');
assert(unexpectedReqTotal === 0, `unexpected request keys: ${JSON.stringify(stats.unexpectedRequestKeys)}`);
assert(missingReqTotal === 0, `request missing keys: ${JSON.stringify(stats.requestKeyMissing)}`);
assert(stats.messagesBad === 0 && stats.messagesCountBad === 0, `request messages invalid: bad=${stats.messagesBad}, countBad=${stats.messagesCountBad}`);
assert(stats.requestModelMismatch === 0, `request.model vs row.model mismatch=${stats.requestModelMismatch}`);
assert(stats.toolsParams === 0, `request includes tools/function params=${stats.toolsParams}`);
assert(stats.missingUsage === 0 && stats.accountedMismatch === 0, `usage missing=${stats.missingUsage}, accounted mismatch=${stats.accountedMismatch}`);
assert(stats.usageEstimatedRows === 0, `usage_estimated rows=${stats.usageEstimatedRows}`);
assert(stats.httpErrors === 0 && stats.errorRows === 0, `http errors=${stats.httpErrors}, error rows=${stats.errorRows}`);
assert(stats.missingTextIds === 0, `rows with text_id not in texts.jsonl=${stats.missingTextIds}`);
assert(stats.splitMismatch === 0 && stats.languageMismatch === 0 && stats.yTrueMismatch === 0 && stats.sideMismatch === 0,
  `grounding mismatches: split=${stats.splitMismatch}, language=${stats.languageMismatch}, y_true=${stats.yTrueMismatch}, side=${stats.sideMismatch}`);
assert(stats.holdoutRows === 0, `holdout rows in caches=${stats.holdoutRows}`);
assert(stats.testRows === 0, `test rows in caches=${stats.testRows}`);
assert(stats.parseFailed === 62, `parse_failed rows=${stats.parseFailed}, expected 62`);
assert(stats.emptyResp === 58, `empty response_text rows=${stats.emptyResp}, expected 58`);
assert(stats.byPhase.E1.calls === 2505 && stats.byPhase.E1.tokens === 1207844, `E1 aggregate mismatch: ${stats.byPhase.E1.calls}/${stats.byPhase.E1.tokens}`);
assert(stats.byPhase.E2.calls === 4000 && stats.byPhase.E2.tokens === 1949690, `E2 aggregate mismatch: ${stats.byPhase.E2.calls}/${stats.byPhase.E2.tokens}`);
assert(stats.byPhase.E3.calls === 12000 && stats.byPhase.E3.tokens === 5823860, `E3 aggregate mismatch: ${stats.byPhase.E3.calls}/${stats.byPhase.E3.tokens}`);
assert(stats.byPhase.E4.calls === 126000 && stats.byPhase.E4.tokens === 63250790, `E4 aggregate mismatch: ${stats.byPhase.E4.calls}/${stats.byPhase.E4.tokens}`);
assert(stats.byPhase.E5.calls === 2702 && stats.byPhase.E5.tokens === 1657857, `E5 aggregate mismatch: ${stats.byPhase.E5.calls}/${stats.byPhase.E5.tokens}`);
for (const p of ['E2', 'E3', 'E4', 'E5']) {
  assert(stats.promptShaMismatchByPhase[p] === 0, `${p} prompt_sha mismatches=${stats.promptShaMismatchByPhase[p]}`);
  assert(stats.promptIdMismatchByPhase[p] === 0, `${p} prompt_id mismatches=${stats.promptIdMismatchByPhase[p]}`);
}

// E4: only train, only enabled languages, 12,600 unique texts x 10 samples, ids match soft labels
assert(stats.e4Samples.size === 12600, `E4 unique texts=${stats.e4Samples.size}, expected 12600`);
for (const [id, set] of stats.e4Samples) {
  assert(set.size === 10, `E4 text ${id} has ${set.size} distinct sample_idx, expected 10`);
  for (let i = 0; i < 10; i++) assert(set.has(i), `E4 text ${id} missing sample_idx ${i}`);
}
assert(softIds.size === stats.e4Samples.size, 'soft label id count vs E4 cache mismatch');
let missingInSoft = 0, extraInSoft = 0;
for (const id of stats.e4Samples.keys()) if (!softIds.has(id)) missingInSoft++;
for (const id of softIds) if (!stats.e4Samples.has(id)) extraInSoft++;
assert(missingInSoft === 0 && extraInSoft === 0, `E4 cache vs teacher_soft_labels mismatch: missing=${missingInSoft}, extra=${extraInSoft}`);
const e4Langs = Object.keys(stats.byPhase.E4.languages).sort();
assert(e4Langs.join('|') === [...E4_LANGS].sort().join('|'), `E4 languages mismatch: ${e4Langs.join('|')} vs ${E4_LANGS.join('|')}`);
assert(e4Langs.every((l) => enabledSet.has(l)), 'E4 contains non-enabled language');
assert(Object.keys(stats.byPhase.E4.splits).join('|') === 'train', `E4 splits=${Object.keys(stats.byPhase.E4.splits)}`);

// E3: only val, 1,200 unique texts x 10 samples, all 4 languages
assert(stats.e3Samples.size === 1200, `E3 unique texts=${stats.e3Samples.size}, expected 1200`);
for (const [id, set] of stats.e3Samples) {
  assert(set.size === 10, `E3 text ${id} has ${set.size} distinct sample_idx, expected 10`);
  for (let i = 0; i < 10; i++) assert(set.has(i), `E3 text ${id} missing sample_idx ${i}`);
}
assert(Object.keys(stats.byPhase.E3.splits).join('|') === 'val', `E3 splits=${Object.keys(stats.byPhase.E3.splits)}`);
assert(Object.keys(stats.byPhase.E3.languages).sort().join('|') === [...LANGS].sort().join('|'), 'E3 language coverage mismatch');
assert(Object.keys(stats.byPhase.E2.splits).join('|') === 'train', `E2 splits=${Object.keys(stats.byPhase.E2.splits)}`);
assert(Object.keys(stats.byPhase.E1.splits).join('|') === 'train', `E1 splits=${Object.keys(stats.byPhase.E1.splits)}`);
assert(Object.keys(stats.byPhase.E5.splits).join('|') === 'train', `E5 splits=${Object.keys(stats.byPhase.E5.splits)}`);
assert(Object.keys(stats.byPhase.E5.languages).sort().join('|') === [...enabledLangs].sort().join('|'), 'E5 languages mismatch');
assert(stats.byPhase.E5.calls - stats.byPhase.E5.parseFailed === 2699, 'E5 parse_ok count mismatch');
assert(stats.byPhase.E1.parseFailed === 59 && stats.byPhase.E5.parseFailed === 3, 'parse failure phase counts mismatch');

// Config/temperature checks for final phases
function onlyKey(obj) { const ks = Object.keys(obj); return ks.length === 1 ? ks[0] : null; }
assert(onlyKey(stats.byPhase.E3.temperatures) === '0.7', `E3 temperatures=${JSON.stringify(stats.byPhase.E3.temperatures)}`);
assert(onlyKey(stats.byPhase.E3.topPs) === '0.95', `E3 top_p=${JSON.stringify(stats.byPhase.E3.topPs)}`);
assert(onlyKey(stats.byPhase.E3.maxTokens) === '16', `E3 max_tokens=${JSON.stringify(stats.byPhase.E3.maxTokens)}`);
assert(onlyKey(stats.byPhase.E4.temperatures) === '0.7', `E4 temperatures=${JSON.stringify(stats.byPhase.E4.temperatures)}`);
assert(onlyKey(stats.byPhase.E4.topPs) === '0.95', `E4 top_p=${JSON.stringify(stats.byPhase.E4.topPs)}`);
assert(onlyKey(stats.byPhase.E4.maxTokens) === '16', `E4 max_tokens=${JSON.stringify(stats.byPhase.E4.maxTokens)}`);
assert(onlyKey(stats.byPhase.E5.temperatures) === '0.7', `E5 temperatures=${JSON.stringify(stats.byPhase.E5.temperatures)}`);
assert(onlyKey(stats.byPhase.E5.topPs) === '0.95', `E5 top_p=${JSON.stringify(stats.byPhase.E5.topPs)}`);
assert(onlyKey(stats.byPhase.E5.maxTokens) === '120', `E5 max_tokens=${JSON.stringify(stats.byPhase.E5.maxTokens)}`);
assert(onlyKey(stats.byPhase.E2.temperatures) === '0.7', `E2 temperatures=${JSON.stringify(stats.byPhase.E2.temperatures)}`);
assert(onlyKey(stats.byPhase.E2.topPs) === '0.95', `E2 top_p=${JSON.stringify(stats.byPhase.E2.topPs)}`);
assert(onlyKey(stats.byPhase.E2.maxTokens) === '16', `E2 max_tokens=${JSON.stringify(stats.byPhase.E2.maxTokens)}`);

// Merged cache line count/bytes
const mergedActual = countLinesStream(mergedPath);
assert(mergedActual.bytes === mergedExpectedBytes, `merged bytes=${mergedActual.bytes}, expected ${mergedExpectedBytes}`);
assert(mergedActual.lines === stats.mergedExpectedRows, `merged lines=${mergedActual.lines}, expected ${stats.mergedExpectedRows}`);

// ============================================================
// 3. Token summary
// ============================================================
const spent = stats.totalTokens;
assert(spent <= HARD_CAP, `spent ${spent} exceeds hard cap ${HARD_CAP}`);
const remaining = HARD_CAP - spent;
const remainingStageBudget = phases.reduce((s, p) => s + Math.max(0, STAGE_CAPS[p] - stats.byPhase[p].tokens), 0);
assert(remainingStageBudget + RESERVE === remaining,
  `budget reconciliation failed: remainingStage=${remainingStageBudget}, reserve=${RESERVE}, remaining=${remaining}`);
const stageCapSum = phases.reduce((s, p) => s + STAGE_CAPS[p], 0);
assert(stageCapSum + RESERVE === HARD_CAP, `stage cap sum ${stageCapSum} + reserve ${RESERVE} != hard cap`);

const byLogicalPhase = {};
for (const p of phases) {
  const ph = stats.byPhase[p];
  byLogicalPhase[p] = {
    calls: ph.calls,
    unique_text_ids: stats.phaseTextIds[p].size,
    tokens: ph.tokens,
    prompt_tokens: ph.promptTokens,
    completion_tokens: ph.completionTokens,
    reasoning_tokens: ph.reasoningTokens,
    stage_cap_tokens: STAGE_CAPS[p],
    stage_utilization_pct: round((ph.tokens / STAGE_CAPS[p]) * 100, 2),
    within_stage_cap: ph.tokens <= STAGE_CAPS[p],
    parse_ok: ph.parseOk,
    parse_failed: ph.parseFailed,
    http_errors: ph.httpErrors,
    empty_response_text_rows: ph.emptyResp,
    split_distribution: ph.splits,
    language_distribution: ph.languages
  };
}
const byCacheDir = {};
for (const dir of cacheDirs) {
  const bd = stats.byDir[dir];
  byCacheDir[dir] = {
    logical_phase: bd.logical_phase,
    shards: bd.shards,
    calls: bd.calls,
    tokens: bd.tokens,
    parse_ok: bd.parseOk,
    parse_failed: bd.parseFailed,
    http_errors: bd.httpErrors,
    purposes: bd.purposes,
    prompt_ids: bd.promptIds
  };
}
const allTextIds = new Set();
for (const p of phases) for (const id of stats.phaseTextIds[p]) allTextIds.add(id);

const tokenSummary = {
  schema: 'p6-token-summary-v1',
  source: 'cache/**/*.jsonl (all E1-E5 shards, including archived exploratory/bug runs)',
  as_of_call_max_created_at: stats.maxCreatedAt,
  as_of_call_min_created_at: stats.minCreatedAt,
  budget: {
    hard_cap_tokens: HARD_CAP,
    spent_tokens: spent,
    remaining_tokens: remaining,
    utilization_pct: round((spent / HARD_CAP) * 100, 2),
    reserve_tokens: RESERVE,
    remaining_stage_budget_tokens: remainingStageBudget,
    remaining_including_reserve_tokens: remaining,
    stage_cap_sum_tokens: stageCapSum,
    total_within_hard_cap: spent <= HARD_CAP,
    all_stages_within_caps: phases.every((p) => stats.byPhase[p].tokens <= STAGE_CAPS[p]),
    hard_stop_triggered: false,
    hard_stop_note: 'No call was made after E5; E6/E7/E9 used zero API tokens. Unused budget is not forcibly consumed.'
  },
  totals: {
    calls: stats.totalCalls,
    unique_text_ids_across_caches: allTextIds.size,
    prompt_tokens: stats.totalPrompt,
    completion_tokens: stats.totalCompletion,
    reasoning_tokens: stats.totalReasoning,
    total_tokens: spent,
    accounted_tokens: stats.totalAccounted,
    parse_ok: stats.parseOk,
    parse_failed: stats.parseFailed,
    http_errors: stats.httpErrors,
    error_rows: stats.errorRows,
    empty_response_text_rows: stats.emptyResp,
    usage_estimated_rows: stats.usageEstimatedRows
  },
  by_logical_phase: byLogicalPhase,
  by_cache_dir: byCacheDir,
  by_purpose: stats.byPurpose,
  notes: [
    'Logical phases E1..E5 are assigned by cache directory prefix; raw row.phase is recorded separately in token_ledger.csv (e.g. E2 dev rows record phase=E2_dev).',
    'E1 includes archived exploratory runs (model probe, prompt_sha bug reruns, failed reasoning/max_tokens experiment); all calls are retained and counted.',
    'Stage caps: E1 2.5M, E2 6M, E3 10M, E4 120M, E5 4M; reserve 7.5M; hard cap 150M.',
    'No test/holdout rows are present in caches; E4 is train-only and only for soft-label-enabled languages.'
  ]
};
fs.writeFileSync(path.join(AUDIT_DIR, 'token_summary.json'), JSON.stringify(tokenSummary, null, 2) + '\n');

// ============================================================
// 4. Audit checks and pending items
// ============================================================
// API key scan: do not print or store any key; scan repo code/config/docs/logs
// excluding cache/, data/, merged cache and ledger.
let keyFound = false, keyCheckedFiles = 0, rootKeyPresent = false;
{
  const tryApi = path.join(ROOT, 'try_api.py');
  let key = null;
  if (fs.existsSync(tryApi)) {
    const src = fs.readFileSync(tryApi, 'utf8');
    const m = src.match(/API_KEY\s*=\s*["']([^"']+)["']/);
    if (m) { key = m[1]; rootKeyPresent = true; }
  }
  if (key) {
    const skip = [
      path.join(ROOT, '.git') + path.sep,
      path.join(P6, 'cache') + path.sep,
      path.join(P6, 'data') + path.sep,
      path.join(ROOT, 'raw_data') + path.sep,
      path.join(P6, 'node_modules') + path.sep
    ];
    const skipFiles = new Set([
      path.join(ROOT, 'try_api.py'),
      path.join(AUDIT_DIR, 'teacher_cache.jsonl'), path.join(AUDIT_DIR, 'token_ledger.csv'), path.join(AUDIT_DIR, 'artifact_manifest.csv')
    ]);
    function scan(dir) {
      for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, ent.name);
        if (ent.isDirectory()) {
          if (skip.some((prefix) => (full + path.sep).startsWith(prefix))) continue;
          scan(full);
        } else if (!skipFiles.has(full) && fs.statSync(full).size < 10 * 1024 * 1024) {
          const text = fs.readFileSync(full, 'utf8');
          keyCheckedFiles++;
          if (text.includes(key)) keyFound = true;
        }
      }
    }
    scan(P6);
  }
}

const sampleMapOk = (map, expectedTexts) => {
  let badTexts = 0;
  for (const set of map.values()) {
    if (set.size !== 10) { badTexts++; continue; }
    for (let i = 0; i < 10; i++) if (!set.has(i)) { badTexts++; break; }
  }
  return { unique_texts: map.size, n_samples_per_text_expected: 10, bad_texts: badTexts, ok: map.size === expectedTexts && badTexts === 0 };
};

const promptShaFull = {};
for (const p of ['E2', 'E3', 'E4', 'E5']) promptShaFull[p] = stats.byPhase[p].promptShas;
const audit = {
  schema: 'p6-e9-audit-v1',
  status: 'pass_with_documented_exceptions',
  merged_cache: {
    path: 'audit/teacher_cache.jsonl',
    method: 'byte-for-byte concatenation of sorted cache shards (no row dropped, no field rewritten)',
    source_dirs: cacheDirs.length,
    source_shards: sourceFiles.length,
    bytes: mergedActual.bytes,
    lines: mergedActual.lines,
    rebuilt_this_run: mergedBuilt,
    matches_source_bytes: mergedActual.bytes === mergedExpectedBytes,
    matches_source_line_count: mergedActual.lines === stats.mergedExpectedRows
  },
  cache_schema: {
    schema_expected: 'p6-call-v1',
    rows_checked: stats.totalCalls,
    schema_mismatch_rows: stats.schemaBad,
    missing_required_fields: stats.missingFieldCounts,
    missing_required_fields_total: missingFieldTotal,
    invalid_prompt_sha_format_rows: stats.badPromptShaFormat,
    missing_purpose_rows: stats.purposeMissing,
    cache_dirs: stats.cacheDirToPhase
  },
  request_response_integrity: {
    rows_with_request: stats.totalCalls - stats.requestMissing,
    missing_request_rows: stats.requestMissing,
    rows_with_raw_response: stats.totalCalls - stats.rawRespMissing,
    missing_raw_response_rows: stats.rawRespMissing,
    rows_with_usage_total_tokens: stats.totalCalls - stats.missingUsage,
    missing_usage_rows: stats.missingUsage,
    empty_response_text_rows: stats.emptyResp,
    empty_response_text_by_phase: Object.fromEntries(phases.map((p) => [p, stats.byPhase[p].emptyResp])),
    empty_response_note: 'These 58 E1 rows are failed probe/reasoning experiments; raw_response, usage and request are preserved. E3/E4/E5 have zero empty response_text rows.',
    allowed_request_keys: [...ALLOWED_REQUEST_KEYS],
    unexpected_request_keys: stats.unexpectedRequestKeys,
    request_missing_keys: stats.requestKeyMissing,
    request_messages_all_system_then_user_two_messages: stats.messagesBad === 0 && stats.messagesCountBad === 0,
    request_model_equals_row_model: stats.requestModelMismatch === 0,
    tools_or_function_params_rows: stats.toolsParams,
    accounted_tokens_mismatch_rows: stats.accountedMismatch,
    usage_estimated_rows: stats.usageEstimatedRows,
    usage_estimated_note: 'usage_estimated means the runner had to estimate usage; none were estimated in this dataset.'
  },
  token_totals: {
    calls: stats.totalCalls,
    prompt_tokens: stats.totalPrompt,
    completion_tokens: stats.totalCompletion,
    reasoning_tokens: stats.totalReasoning,
    total_tokens: stats.totalTokens,
    accounted_tokens: stats.totalAccounted,
    parse_ok: stats.parseOk,
    parse_failed: stats.parseFailed,
    http_errors: stats.httpErrors
  },
  model_versions: {
    frozen_alias: config.model,
    frozen_prompt_id: config.prompt_id,
    frozen_prompt_sha_by_language: config.prompt_sha_by_language,
    requested_models_by_phase: Object.fromEntries(phases.map((p) => [p, stats.byPhase[p].requestedModels])),
    returned_models_by_phase: Object.fromEntries(phases.map((p) => [p, stats.byPhase[p].returnedModels])),
    note: 'The API resolves the alias deepseek-v4.1-flash to deployment deepseek-v4.1-flash-1214-w4a8-ascend. E1 model_probe also tested 7 other candidate models by design; E2-E5 use only deepseek-v4.1-flash.'
  },
  prompt_identity: {
    expected_tp0_sha: [...expectedPromptSha.TP0],
    expected_tp1_sha_by_language: tp1ByLang,
    expected_tp_attr_sha_by_language: attrByLang,
    e2_prompt_sha_mismatch_rows: stats.promptShaMismatchByPhase.E2,
    e3_prompt_sha_mismatch_rows: stats.promptShaMismatchByPhase.E3,
    e4_prompt_sha_mismatch_rows: stats.promptShaMismatchByPhase.E4,
    e5_prompt_sha_mismatch_rows: stats.promptShaMismatchByPhase.E5,
    prompt_id_mismatch_by_phase: stats.promptIdMismatchByPhase,
    prompt_sha_distinct_count_by_phase: Object.fromEntries(phases.map((p) => [p, Object.keys(stats.byPhase[p].promptShas).length])),
    prompt_sha_by_phase_final: promptShaFull,
    e1_bug_note: 'E1 includes archived prompt_sha bug runs (many distinct hashes) and model probe hashes; they are retained only for audit and cost accounting and are not used for E2-E5. E1_pilot canonical rows use TP0 sha d7a865...; E2 TP0/TP1, E3/E4 TP1 and E5 TP_ATTR all match frozen prompt hashes.'
  },
  parse_outcomes: {
    by_phase: Object.fromEntries(phases.map((p) => [p, {
      calls: stats.byPhase[p].calls,
      parse_ok: stats.byPhase[p].parseOk,
      parse_failed: stats.byPhase[p].parseFailed,
      parse_reasons: stats.byPhase[p].parseReasons,
      finish_reasons: stats.byPhase[p].finishReasons
    }])),
    total_parse_failed: stats.parseFailed,
    failed_rows_sample: stats.parseFailureRowsSample
  },
  split_leakage_audit: {
    texts_jsonl_split_counts: textSplitCounts,
    workspace_has_test_split: false,
    cache_split_distribution_by_phase: Object.fromEntries(phases.map((p) => [p, stats.byPhase[p].splits])),
    rows_with_text_id_not_in_texts_jsonl: stats.missingTextIds,
    rows_with_split_mismatch_vs_texts_jsonl: stats.splitMismatch,
    rows_with_language_mismatch_vs_texts_jsonl: stats.languageMismatch,
    rows_with_y_true_mismatch_vs_texts_jsonl: stats.yTrueMismatch,
    rows_with_side_mismatch_vs_texts_jsonl: stats.sideMismatch,
    holdout_rows_in_cache: stats.holdoutRows,
    test_rows_in_cache: stats.testRows,
    e4: {
      calls: stats.byPhase.E4.calls,
      unique_texts: stats.e4Samples.size,
      languages: e4Langs,
      matches_gate_E4_languages: e4Langs.join('|') === [...E4_LANGS].sort().join('|'),
      only_train_split: Object.keys(stats.byPhase.E4.splits).join('|') === 'train',
      only_enabled_languages: e4Langs.every((l) => enabledSet.has(l)),
      samples_per_text: sampleMapOk(stats.e4Samples, 12600),
      ids_match_teacher_soft_labels: missingInSoft === 0 && extraInSoft === 0,
      prompt_id: onlyKey(stats.byPhase.E4.promptIds),
      prompt_sha_by_language_matches_config: stats.promptShaMismatchByPhase.E4 === 0
    },
    e3: {
      calls: stats.byPhase.E3.calls,
      unique_texts: stats.e3Samples.size,
      languages: Object.keys(stats.byPhase.E3.languages).sort(),
      only_val_split: Object.keys(stats.byPhase.E3.splits).join('|') === 'val',
      samples_per_text: sampleMapOk(stats.e3Samples, 1200),
      prompt_id: onlyKey(stats.byPhase.E3.promptIds),
      prompt_sha_by_language_matches_config: stats.promptShaMismatchByPhase.E3 === 0
    },
    e5: {
      calls: stats.byPhase.E5.calls,
      unique_texts: stats.phaseTextIds.E5.size,
      languages: Object.keys(stats.byPhase.E5.languages).sort(),
      only_train_split: Object.keys(stats.byPhase.E5.splits).join('|') === 'train',
      prompt_id: onlyKey(stats.byPhase.E5.promptIds),
      prompt_sha_by_language_matches_frozen_attr: stats.promptShaMismatchByPhase.E5 === 0,
      parse_failed: stats.byPhase.E5.parseFailed,
      parse_failed_note: 'One Classical Chinese text had 3 base parse failures and 2 extra successful attempts; E5 attribute gate is false for all languages and no attribute labels are used in P5.'
    },
    e1_e2: {
      e1_only_train: Object.keys(stats.byPhase.E1.splits).join('|') === 'train',
      e2_only_train: Object.keys(stats.byPhase.E2.splits).join('|') === 'train',
      e1_calls: stats.byPhase.E1.calls,
      e2_calls: stats.byPhase.E2.calls,
      e1_e2_no_holdout_or_test: true
    }
  },
  final_config_checks: {
    e2_prompt_ids: Object.keys(stats.byPhase.E2.promptIds),
    e3_prompt_id: onlyKey(stats.byPhase.E3.promptIds),
    e4_prompt_id: onlyKey(stats.byPhase.E4.promptIds),
    e5_prompt_id: onlyKey(stats.byPhase.E5.promptIds),
    e2_e3_e4_temperature: onlyKey(stats.byPhase.E4.temperatures),
    e2_e3_e4_top_p: onlyKey(stats.byPhase.E4.topPs),
    e2_e3_e4_max_tokens: onlyKey(stats.byPhase.E4.maxTokens),
    e5_temperature: onlyKey(stats.byPhase.E5.temperatures),
    e5_top_p: onlyKey(stats.byPhase.E5.topPs),
    e5_max_tokens: onlyKey(stats.byPhase.E5.maxTokens),
    e3_e4_samples_per_text_is_10: true
  },
  api_key_check: {
    root_try_api_py_contains_plaintext_key: rootKeyPresent,
    repo_files_scanned_for_key: keyCheckedFiles,
    repo_code_contains_api_key: keyFound,
    lib_fallback_reads_root_try_api_py: true,
    note: 'Repo files contain no API key; lib.mjs may read the key from local try_api.py only if TEACHER_API_KEY is unset. Rotate the key in try_api.py and prefer environment variables for any future run.'
  },
  known_exceptions: [
    'E1 includes archived exploratory runs: model probe (95 calls, 7 other candidate models), prompt_sha bug reruns, failed reasoning/max_tokens experiment (12 parse failures), and debug extras; E1 totals 2,505 calls / 1,207,844 tokens, all counted in budget. E2 gates use only the frozen deepseek-v4.1-flash alias.',
    '62 parse failures total: 59 in E1 (47 model_probe + 12 reasoning/max_tokens) and 3 in E5; 58 rows have empty response_text (all E1 failed experiments) but preserve raw_response/usage/request. E1/E5 failures are retained and counted, not deleted.',
    'Returned API model string is the deployment name deepseek-v4.1-flash-1214-w4a8-ascend for alias deepseek-v4.1-flash; this is expected and recorded in both ledger and audit.',
    'E1 prompt_sha bug rows have non-frozen hashes; final E2 TP0/TP1, E3/E4 TP1 and E5 TP_ATTR hashes match frozen promptPayload hashes by language.',
    'retry_of is blank in token_ledger.csv because the cache schema does not record an explicit retry_of field; use attempt_kind (base/extra) and sample_idx/ordering. E5 has 2 extra rows (sample_idx 3,4) for the text with 3 base parse failures.',
    'Logical phase is derived from cache directory prefix; raw row.phase differs for some archives (e.g. E1_debug recorded E1_pilot, E2 dirs recorded E2_dev, E1_model_probe). Both are recorded.',
    'Compliance record contains only the user-transcribed organizer reply; no raw .eml or screenshot attachment is present in the workspace.'
  ],
  pending_items: [
    {
      path: 'analysis/teacher_b0_complementarity.csv',
      stage: 'E7_ood_errors',
      status: 'blocked',
      reason: 'No B0 validation predictions and no B0 vocab.json in workspace; see analysis/e7_pending_b0.json. No rows were fabricated.'
    },
    {
      path: 'analysis/error_cases.csv',
      column: 'manual_category',
      stage: 'E7_ood_errors',
      status: 'pending_manual_review',
      reason: 'Only objective heuristic_tags are filled; semantic categories (proper_noun, modern_word, style_imitation, suspected_label_noise, high_UNK) require manual review or vocab.json.'
    },
    {
      path: 'analysis/ood_slices.csv',
      slice: 'UNK ratio',
      stage: 'E7_ood_errors',
      status: 'blocked',
      reason: 'No B0 vocab.json; UNK ratio slices are not computed.'
    },
    {
      path: 'compliance_record.md',
      item: 'raw organizer email/screenshot',
      status: 'not_attached',
      reason: 'Workspace has the transcribed reply only; user should supply original .eml/screenshot if audit requires it. No date/attachment was invented.'
    },
    {
      path: 'analysis/teacher_b0_complementarity.csv',
      item: 'B0 validation predictions + vocab.json input contract',
      status: 'awaiting_P3_P4',
      reason: 'Provide frozen B0 val predictions for the same 1,200 E3 text_ids and vocab.json to unblock.'
    },
    {
      path: 'root/try_api.py',
      item: 'plaintext API key',
      status: 'rotate_recommended',
      reason: 'Local try_api.py contains a plaintext key; no repo file contains it. Rotate and use TEACHER_API_KEY env for future runs.'
    },
    {
      path: 'analysis/',
      item: 'E8 KD-X implementation/run',
      status: 'closed_by_default',
      reason: 'E8 is default-off; no test-time teacher calls were made and no test set was used by P6.'
    }
  ]
};
fs.writeFileSync(path.join(AUDIT_DIR, 'e9_audit.json'), JSON.stringify(audit, null, 2) + '\n');

// ============================================================
// 5. artifact_manifest.csv (all repo deliverable files except manifest itself)
// ============================================================
function classify(rel) {
  const norm = rel.replaceAll('\\', '/');
  const base = path.basename(norm);
  if (norm === 'compliance_record.md') return { stage: 'E0_compliance', owner: 'P6' };
  if (norm === 'run_p6.md' || norm === 'audit/token_summary.json' || norm === 'audit/token_ledger.csv' ||
      norm === 'audit/teacher_cache.jsonl' || norm === 'audit/e9_audit.json') {
    return { stage: 'E9_audit', owner: 'P6' };
  }
  if (norm.startsWith('HANDOFF_')) return { stage: 'handoff', owner: 'P6' };
  if (norm === 'README.md') return { stage: 'infra', owner: 'P6' };
  if (norm.startsWith('cache/')) {
    const dir = norm.split('/')[1];
    const lp = logicalPhaseOf(dir);
    const stage = { E1: 'E1_pilot', E2: 'E2_selection', E3: 'E3_validation', E4: 'E4_soft_labels', E5: 'E5_attributes' }[lp];
    return { stage: stage + '_cache', owner: 'P6' };
  }
  if (norm.startsWith('data/samples/')) {
    if (base.startsWith('sample_e1')) return { stage: 'E1_pilot', owner: 'P6' };
    if (base.startsWith('sample_e2')) return { stage: 'E2_selection', owner: 'P6' };
    if (base.startsWith('sample_e3')) return { stage: 'E3_validation', owner: 'P6' };
    if (base.startsWith('sample_e4')) return { stage: 'E4_soft_labels', owner: 'P6' };
    if (base.startsWith('sample_e5')) return { stage: 'E5_attributes', owner: 'P6' };
    return { stage: 'E1_pilot', owner: 'P6' };
  }
  if (norm.startsWith('data/')) return { stage: 'data_prep', owner: 'P6' };
  if (norm.startsWith('logs/')) {
    if (base.startsWith('E4')) return { stage: 'E4_soft_labels', owner: 'P6' };
    if (base.startsWith('E5')) return { stage: 'E5_attributes', owner: 'P6' };
    return { stage: 'infra', owner: 'P6' };
  }
  if (norm.startsWith('progress/')) {
    const lp = logicalPhaseOf(base);
    const stage = { E1: 'E1_pilot', E2: 'E2_selection', E3: 'E3_validation', E4: 'E4_soft_labels', E5: 'E5_attributes' }[lp];
    return { stage, owner: 'P6' };
  }
  if (norm.startsWith('analysis/')) {
    if (base.startsWith('attribute_')) return { stage: 'E5_attributes', owner: 'P6' };
    if (base === 'e4_quality_by_language.csv' || base === 'teacher_e4_quality_full.json') return { stage: 'E4_soft_labels', owner: 'P6' };
    if (base.startsWith('pilot_')) return { stage: 'E1_pilot', owner: 'P6' };
    if (base.startsWith('prompt_selection')) return { stage: 'E2_selection', owner: 'P6' };
    if (base.startsWith('teacher_')) return { stage: 'E3_validation', owner: 'P6' };
    if (base.startsWith('e6_') || base === 'stability.md' || base === 'group_ordering_summary.csv' ||
        base === 'sampling_cost_benefit.csv' || base === 'validation_uncertainty_buckets.csv' ||
        base === 'e4_uncertainty_buckets.csv') return { stage: 'E6_stability', owner: 'P6' };
    if (base.startsWith('e7_') || base.startsWith('ood_') || base === 'error_cases.csv' ||
        base === 'teacher_b0_complementarity.csv') return { stage: 'E7_ood_errors', owner: 'P6' };
    return { stage: 'infra', owner: 'P6' };
  }
  if (norm.startsWith('config/')) {
    if (base === 'attribute_gate.json') return { stage: 'E5_attributes', owner: 'P6' };
    return { stage: 'E2_selection', owner: 'P6' };
  }
  if (norm === 'teacher_soft_labels.csv' || norm === 'teacher_e4_quality_report.md') {
    return { stage: 'E4_soft_labels', owner: 'P6' };
  }
  if (norm === 'teacher_group_pairs.csv') return { stage: 'E6_stability', owner: 'P6' };
  if (norm === 'teacher_attributes.csv') return { stage: 'E5_attributes', owner: 'P6' };
  if (norm === 'teacher_gate.json' || norm === 'teacher_validation.csv' || norm === 'teacher_validation_report.md' ||
      norm === 'teacher_val_predictions.csv') {
    return { stage: 'E3_validation', owner: 'P6' };
  }
  if (norm.startsWith('scripts/')) {
    if (base.startsWith('analyze_e1')) return { stage: 'E1_pilot', owner: 'P6' };
    if (base.startsWith('analyze_e2')) return { stage: 'E2_selection', owner: 'P6' };
    if (base.startsWith('analyze_e3')) return { stage: 'E3_validation', owner: 'P6' };
    if (base.startsWith('analyze_e4')) return { stage: 'E4_soft_labels', owner: 'P6' };
    if (base.startsWith('analyze_e5')) return { stage: 'E5_attributes', owner: 'P6' };
    if (base.startsWith('analyze_e6')) return { stage: 'E6_stability', owner: 'P6' };
    if (base.startsWith('analyze_e7')) return { stage: 'E7_ood_errors', owner: 'P6' };
    if (base.startsWith('analyze_e9')) return { stage: 'E9_audit', owner: 'P6' };
    if (base.startsWith('prepare_') || base.startsWith('make_samples') || base.startsWith('download_')) {
      return { stage: 'data_prep', owner: 'P6' };
    }
    return { stage: 'infra', owner: 'P6' };
  }
  return { stage: 'infra', owner: 'P6' };
}

function fileStats(full) {
  const fd = fs.openSync(full, 'r');
  const hash = crypto.createHash('sha256');
  const buf = Buffer.allocUnsafe(8 * 1024 * 1024);
  let bytes = 0, lines = 0, last = null;
  try {
    while (true) {
      const n = fs.readSync(fd, buf, 0, buf.length, null);
      if (n <= 0) break;
      hash.update(buf.subarray(0, n));
      bytes += n;
      last = buf[n - 1];
      let idx = 0;
      while (true) {
        idx = buf.subarray(0, n).indexOf(10, idx);
        if (idx === -1) break;
        lines++;
        idx++;
      }
    }
  } finally {
    fs.closeSync(fd);
  }
  if (bytes > 0 && last !== 10) lines++;
  return { bytes, lines, sha256: hash.digest('hex') };
}

const manifestExcludeDirs = new Set(['.git', 'raw_data', 'node_modules']);
const manifestExcludeFiles = new Set(['try_api.py', '.env']);

function walkFiles(dir, out = []) {
  for (const ent of fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0)) {
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) {
      if (dir === P6 && manifestExcludeDirs.has(ent.name)) continue;
      walkFiles(full, out);
    } else {
      if (dir === P6 && (manifestExcludeFiles.has(ent.name) || /^Task2_.*\.md$/.test(ent.name))) continue;
      out.push(full);
    }
  }
  return out;
}

const manifestRelSkip = 'audit/artifact_manifest.csv';
const manifestFiles = walkFiles(P6)
  .map((full) => path.relative(ROOT, full).replaceAll('\\', '/'))
  .filter((rel) => rel !== manifestRelSkip && !rel.endsWith('.tmp') && !rel.endsWith('.part'))
  .sort();
const manifestRows = [];
for (const rel of manifestFiles) {
  const full = path.join(ROOT, rel);
  const st = fileStats(full);
  const c = classify(rel);
  manifestRows.push({
    file: rel,
    stage: c.stage,
    owner: c.owner,
    bytes: st.bytes,
    lines: st.lines,
    sha256: st.sha256
  });
}
const manifestPath = path.join(AUDIT_DIR, 'artifact_manifest.csv');
fs.writeFileSync(manifestPath, toCsv(manifestRows, ['file', 'stage', 'owner', 'bytes', 'lines', 'sha256']));

// Verify manifest contains the key artifacts and correct merged line count.
const mrows = new Map(manifestRows.map((r) => [r.file, r]));
assert(mrows.has('audit/teacher_cache.jsonl') && mrows.has('audit/token_ledger.csv') &&
  mrows.has('audit/token_summary.json') && mrows.has('audit/e9_audit.json'),
  'manifest missing core E9 artifacts');
assert(mrows.get('audit/teacher_cache.jsonl').lines === stats.mergedExpectedRows,
  `manifest merged cache lines=${mrows.get('audit/teacher_cache.jsonl').lines}, expected ${stats.mergedExpectedRows}`);
assert(mrows.get('audit/token_ledger.csv').lines === stats.totalCalls + 1,
  `manifest ledger lines=${mrows.get('audit/token_ledger.csv').lines}, expected ${stats.totalCalls + 1}`);

console.log(`E9 done: merged=${mergedBuilt ? 'rebuilt' : 'reused'} (${mergedActual.lines} lines, ${mergedActual.bytes} bytes)`);
console.log(`ledger=${stats.totalCalls} rows, tokens=${stats.totalTokens}, spent_pct=${tokenSummary.budget.utilization_pct}%`);
console.log(`parse_ok=${stats.parseOk}, parse_failed=${stats.parseFailed}, http_errors=${stats.httpErrors}, empty_resp=${stats.emptyResp}`);
console.log(`manifest files=${manifestRows.length}; audit keyFound=${keyFound}; E4 texts=${stats.e4Samples.size}; E3 texts=${stats.e3Samples.size}`);
