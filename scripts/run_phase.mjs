import fs from 'node:fs';
import path from 'node:path';
import {
  ROOT, P6, CACHE_DIR, PROGRESS_DIR, ensureDirs, loadApiConfig, promptPayload,
  parseResponse, requestChat, extractResponseFields, loadPhaseCache, scanAllCaches,
  sha256, sleep
} from './lib.mjs';

ensureDirs();

function args() {
  const a = process.argv.slice(2);
  const o = {};
  for (let i = 0; i < a.length; i++) {
    if (a[i].startsWith('--')) {
      const k = a[i].slice(2);
      const v = a[i + 1] && !a[i + 1].startsWith('--') ? a[++i] : true;
      o[k] = v;
    }
  }
  return o;
}
const A = args();
const phase = A.phase || 'E1_pilot';
const cacheDirName = A['cache-dir'] || phase;
const sampleFile = A.sample;
const model = A.model;
const promptId = A.prompt || 'TP0';
const k = Number(A.k || 5);
const concurrency = Number(A.concurrency || 20);
const temperature = Number(A.temperature || 0.7);
const topP = Number(A['top-p'] || 0.95);
const phaseCap = Number(A['phase-cap'] || 1e12);
const totalCap = Number(A['total-cap'] || 150000000);
const budgetGroup = A['budget-group'] || cacheDirName;
const purpose = A.purpose || phase;
const maxExtra = Number(A['max-extra'] || 2);
if (!sampleFile || !model) { console.error('required: --sample --model'); process.exit(2); }

const api = loadApiConfig();
const sample = JSON.parse(fs.readFileSync(sampleFile, 'utf8'));
const phaseDir = path.join(CACHE_DIR, cacheDirName);
fs.mkdirSync(phaseDir, { recursive: true });

function accountTokens(resp, messages, maxTokens) {
  const usage = resp.usage;
  let total = Number(usage?.total_tokens);
  let estimated = false;
  if (!Number.isFinite(total) || total <= 0) {
    total = Math.ceil(JSON.stringify(messages).length / 3) + Number(maxTokens || 16);
    estimated = true;
  }
  return { accounted_tokens: total, usage_estimated: estimated };
}

function cacheKey(r) {
  return `${r.model}|${r.prompt_sha}|${r.text_id}|${r.sample_idx}`;
}
function loadGroupRows() {
  // budgetGroup === cacheDirName normally; for E2 scan all E2_dev* candidate dirs.
  if (budgetGroup === cacheDirName) return loadPhaseCache(cacheDirName);
  const rows = [];
  for (const d of fs.readdirSync(CACHE_DIR)) {
    if (!fs.statSync(path.join(CACHE_DIR, d)).isDirectory()) continue;
    if (d === budgetGroup || d.startsWith(budgetGroup + '__')) {
      rows.push(...loadPhaseCache(d));
    }
  }
  return rows;
}

const allRows = loadGroupRows();
const cache = new Map();
for (const r of allRows) cache.set(cacheKey(r), r);
const priorAll = scanAllCaches();
let totalTokens = priorAll.totalTokens;
let phaseTokens = allRows.reduce((s, r) => s + Number(r.accounted_tokens || 0), 0);
let phaseCalls = allRows.length;
let stopReason = null;
let completed = 0;

function textStatus(t) {
  const rows = [];
  for (const r of allRows) if (r.model === model && r.prompt_sha === currentPromptSha && r.text_id === t.text_id) rows.push(r);
  const valid = rows.filter((r) => r.parsed?.ok).length;
  return { rows, attempts: rows.length, valid };
}
let currentPromptSha = sha256(JSON.stringify(promptPayload(promptId, sample.rows[0].text, sample.rows[0].language).messages));

// Cache prompt hashes per language because TP1 includes language.
const promptByLang = new Map();

const stats = {
  phase, cache_dir: cacheDirName, sample: sampleFile, model, prompt_id: promptId, k, target: k,
  started_at: new Date().toISOString(), warm_calls: allRows.length, warm_tokens: phaseTokens,
  inserted: 0, transport_fail: 0, parse_fail: 0, http_error: 0
};

function writeProgress(extra = {}) {
  const p = {
    ...stats, ...extra,
    phase_tokens: phaseTokens, total_tokens_all: totalTokens, phase_calls_total: phaseCalls,
    active_tasks_done_this_run: completed, stop_reason: stopReason,
    updated_at: new Date().toISOString()
  };
  fs.writeFileSync(path.join(PROGRESS_DIR, `${cacheDirName}.progress.json`), JSON.stringify(p, null, 2) + '\n');
}

async function executeTask(task) {
  const t = task.text;
  const payload = promptPayload(promptId, t.text, t.language);
  const messages = payload.messages;
  const requested = {
    model, messages, temperature, top_p: topP, max_tokens: payload.max_tokens, n: 1, stream: false,
    chat_template_kwargs: { enable_thinking: false }
  };
  const resp = await requestChat(api, { model, messages, temperature, top_p: topP, max_tokens: payload.max_tokens });
  const fields = extractResponseFields(resp);
  const parsed = resp.ok ? parseResponse(payload.parse, fields.response_text) : { ok: false, reason: fields.error || 'http_error' };
  const acct = accountTokens({ usage: fields.usage }, messages, payload.max_tokens);
  const row = {
    schema: 'p6-call-v1',
    run_id: A['run-id'] || 'p6-run',
    phase,
    purpose,
    task_kind: payload.parse === 'attrs' ? 'attribute' : 'classification',
    text_id: t.text_id,
    group_id: t.group_id,
    record_id: t.record_ids?.[0] ?? null,
    side: t.side,
    y_true: t.y_true,
    language: t.language,
    split: t.split,
    prompt_id: promptId,
    prompt_sha: payload.prompt_sha,
    request_sha: payload.request_sha,
    model,
    requested_model: model,
    returned_model: fields.raw_response?.model ?? null,
    sample_idx: task.sample_idx,
    attempt_kind: task.kind,
    temperature,
    top_p: topP,
    request: requested,
    response_text: fields.response_text,
    reasoning_text: fields.reasoning_text,
    raw_response_id: fields.raw_response_id,
    finish_reason: fields.finish_reason,
    usage: fields.usage,
    accounted_tokens: acct.accounted_tokens,
    usage_estimated: acct.usage_estimated,
    parsed,
    http_status: fields.http_status,
    latency_ms: fields.latency_ms,
    transport_attempts: resp.transportAttempts,
    error: fields.error,
    max_tokens: payload.max_tokens,
    created_at: new Date().toISOString(),
    raw_response: fields.raw_response
  };
  // Append immediately; one line per API call.
  const line = JSON.stringify(row) + '\n';
  const shard = path.join(phaseDir, `${t.language.replace(/[^A-Za-z0-9_-]+/g, '_')}.jsonl`);
  fs.appendFileSync(shard, line, 'utf8');
  cache.set(cacheKey(row), row);
  allRows.push(row);
  totalTokens += acct.accounted_tokens;
  phaseTokens += acct.accounted_tokens;
  phaseCalls++;
  stats.inserted++;
  if (!resp.ok) stats.transport_fail++;
  else if (!parsed.ok) stats.parse_fail++;
  else stats.transport_fail += 0;
  if (!resp.ok) stats.http_error++;
  completed++;
  if (completed % 25 === 0) {
    writeProgress({ last_text_id: t.text_id });
    console.log(`[${phase}/${model}/${promptId}] inserted=${completed} calls=${phaseCalls} phase_tokens=${phaseTokens} total=${totalTokens} parse_fail=${stats.parse_fail} transport_fail=${stats.transport_fail}`);
  }
}

async function runPool(tasks) {
  let next = 0, active = 0;
  let stopped = false;
  const estimatePerCall = promptId === 'TP_ATTR' ? 6000 : 5000;
  async function worker() {
    while (true) {
      if (stopped) return;
      const idx = next++;
      if (idx >= tasks.length) return;
      if (totalTokens + (active + 1) * estimatePerCall > totalCap ||
          phaseTokens + (active + 1) * estimatePerCall > phaseCap) {
        stopped = true;
        stopReason = stopReason || `budget_guard: total=${totalTokens} phase=${phaseTokens} active=${active}`;
        return;
      }
      active++;
      try {
        await executeTask(tasks[idx]);
      } catch (e) {
        // Defensive: never lose an already-paid call. Log the failure and keep going.
        console.error('executeTask error', e);
        stats.transport_fail++;
      } finally {
        active--;
      }
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, Math.max(1, tasks.length)) }, worker));
}

function buildBaseTasks() {
  const tasks = [];
  for (const t of sample.rows) {
    const p = promptByLang.get(t.language) || promptPayload(promptId, t.text, t.language);
    promptByLang.set(t.language, p);
    const rowMap = new Map();
    for (const r of allRows) if (r.model === model && r.prompt_sha === p.prompt_sha && r.text_id === t.text_id) rowMap.set(r.sample_idx, r);
    let valid = 0;
    for (const r of rowMap.values()) if (r.parsed?.ok) valid++;
    if (valid >= k) continue;
    for (let s = 0; s < k; s++) {
      if (rowMap.has(s)) continue;
      if (rowMap.size >= k + maxExtra) break;
      tasks.push({ text: t, sample_idx: s, kind: 'base' });
    }
  }
  return tasks;
}

function buildExtraTasks() {
  const tasks = [];
  for (const t of sample.rows) {
    const p = promptByLang.get(t.language) || promptPayload(promptId, t.text, t.language);
    promptByLang.set(t.language, p);
    const rows = allRows.filter((r) => r.model === model && r.prompt_sha === p.prompt_sha && r.text_id === t.text_id);
    const valid = rows.filter((r) => r.parsed?.ok).length;
    if (valid >= k || rows.length >= k + maxExtra) continue;
    const used = new Set(rows.map((r) => r.sample_idx));
    for (let s = k; s < k + maxExtra; s++) {
      if (!used.has(s)) { tasks.push({ text: t, sample_idx: s, kind: 'extra' }); break; }
    }
  }
  return tasks;
}

async function main() {
  console.log(`phase=${phase} dir=${cacheDirName} model=${model} prompt=${promptId} k=${k} sample=${sample.rows.length} warm=${allRows.length} phase_tokens=${phaseTokens} total=${totalTokens}`);
  writeProgress({ stage: 'start' });
  const base = buildBaseTasks();
  console.log('base tasks', base.length, 'estimated tokens', base.length * 600);
  if (base.length) await runPool(base);
  if (!stopReason) {
    for (let r = 0; r < maxExtra; r++) {
      const extra = buildExtraTasks();
      console.log('extra round', r + 1, 'tasks', extra.length);
      if (!extra.length) break;
      await runPool(extra);
      if (stopReason) break;
    }
  }
  stats.finished_at = new Date().toISOString();
  writeProgress({ stage: 'finished', stage2: stopReason || 'complete' });
  console.log(JSON.stringify({ phase, cacheDirName, inserted: stats.inserted, parse_fail: stats.parse_fail, transport_fail: stats.transport_fail, phaseTokens, totalTokens, phaseCalls, stopReason }, null, 2));
}
main().catch((e) => { console.error('FATAL', e); writeProgress({ stage: 'fatal', error: String(e.stack || e) }); process.exit(1); });
