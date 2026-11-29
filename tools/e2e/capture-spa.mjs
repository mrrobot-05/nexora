// Real-browser capture of the new Nexora SPA (React/Vite built assets served by
// FastAPI on :8000). Chrome via Playwright `channel: 'chrome'`.
//
// Run:  cd tools/e2e && node capture-spa.mjs
// Outputs: docs/assets/demo/spa/{ask-empty,ask-answer,ask-sources,documents,
//          evaluation,traces}.png and spa-demo.webm, plus
//          docs/assets/demo/CAPTIONS.md generated from the captured values.
import { chromium } from 'playwright';
import { promises as fs } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..', '..');
const OUT = path.join(ROOT, 'docs', 'assets', 'demo', 'spa');
const CAPTIONS = path.join(ROOT, 'docs', 'assets', 'demo', 'CAPTIONS.md');
const TEMP_BASE = path.join(process.env.LOCALAPPDATA || os.tmpdir(), 'Temp', 'opencode');
const META = path.join(TEMP_BASE, 'nexora-spa-capture.json');
const URL = 'http://127.0.0.1:8000/';
const VIEWPORT = { width: 1440, height: 900 };
const QUESTION = 'What is the refund window?';
const PAUSE_MS = Number(process.env.CAPTURE_PAUSE_MS ?? 1800);
const TARGET_MS = Number(process.env.CAPTURE_TARGET_MS ?? 33000);

const startedAt = Date.now();
const notes = [];
const frames = [];
let page;
let failed = null;

const elapsed = () => Date.now() - startedAt;
const mark = async (label, { hold = true } = {}) => {
  console.log(`[${String(Math.round(elapsed() / 1000)).padStart(3)}s] ${label}`);
  if (hold && PAUSE_MS > 0) await page.waitForTimeout(PAUSE_MS);
};

const uniqueColours = async (pngBuffer) => {
  const b64 = pngBuffer.toString('base64');
  return page.evaluate(async (encoded) => {
    const image = new Image();
    image.src = `data:image/png;base64,${encoded}`;
    await image.decode();
    const canvas = document.createElement('canvas');
    canvas.width = 360;
    canvas.height = 225;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const colours = new Set();
    for (let i = 0; i < data.length; i += 4) {
      colours.add((data[i] << 16) | (data[i + 1] << 8) | data[i + 2]);
    }
    return colours.size;
  }, b64);
};

const shot = async (name) => {
  const target = path.join(OUT, name);
  const buffer = await page.screenshot({ path: target, animations: 'disabled' });
  const stat = await fs.stat(target);
  const colours = await uniqueColours(buffer);
  frames.push({ file: `spa/${name}`, bytes: stat.size, unique_colours: colours });
  if (stat.size <= 20 * 1024) throw new Error(`${name} is only ${stat.size} bytes (expected >20 KB)`);
  if (colours < 40) throw new Error(`${name} looks blank (${colours} unique colours)`);
  await mark(`screenshot ${name}: ${stat.size} bytes, ${colours} colours`, { hold: false });
};

const waitFor = async (predicate, timeoutMs, label) => {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error(`Timed out waiting for ${label}`);
    await page.waitForTimeout(100);
  }
};

const clean = (text) => (text || '').replace(/\s+/g, ' ').trim();

const submitQuestion = async () => {
  const input = page.getByRole('textbox', { name: 'Question' });
  await input.waitFor({ timeout: 30000 });
  await input.click();
  await input.pressSequentially(QUESTION, { delay: 35 }); // visible typing in the video
  await input.press('Enter');
};

const waitForAnswer = async () => {
  await page.waitForFunction(
    () => {
      const pending = document.body.innerText.includes('Retrieving evidence and drafting an answer');
      return !pending && !!document.querySelector('.answer-markdown');
    },
    null,
    { timeout: 90000 },
  );
};

await fs.mkdir(OUT, { recursive: true });
await fs.mkdir(TEMP_BASE, { recursive: true });
const videoDir = await fs.mkdtemp(path.join(TEMP_BASE, 'nexora-spa-video-'));

const browser = await chromium.launch({ channel: 'chrome', headless: true });
const context = await browser.newContext({
  viewport: VIEWPORT,
  deviceScaleFactor: 2,
  locale: 'en-US',
  recordVideo: { dir: videoDir, size: VIEWPORT },
});
// The SPA must render under the API's own CSP — no header stripping.
page = await context.newPage();
const video = page.video();
const queryPayloads = [];
page.on('response', async (response) => {
  if (response.url().includes('/api/v1/query') && response.request().method() === 'POST') {
    try {
      queryPayloads.push(await response.json());
    } catch { /* a non-JSON error response is handled by the UI */ }
  }
});

const captured = {};
try {
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.getByRole('heading', { name: 'Ask a question about your documents' }).waitFor({ timeout: 60000 });
  await page.getByText('Operational', { exact: true }).waitFor({ timeout: 60000 });
  await page.getByRole('button', { name: 'All documents' }).waitFor({ timeout: 30000 });
  notes.push('Landing: sidebar health "Operational" + document filter "All documents" waited on before capture.');
  captured.healthPanel = clean(await page.locator('aside').filter({ hasText: 'System health' }).first().innerText());
  captured.topBar = clean(await page.locator('header').innerText());
  await shot('ask-empty.png');
  await mark('landing hold');

  await submitQuestion();
  await waitForAnswer();
  await waitFor(() => queryPayloads.length > 0, 15000, 'query response payload');
  const assess = () => {
    const payload = queryPayloads[queryPayloads.length - 1] ?? {};
    const answer = payload.answer ?? '';
    return {
      payload,
      grounded:
        payload.abstained === false &&
        payload.degraded === false &&
        payload.validation?.passed === true &&
        (payload.citations?.length ?? 0) > 0 &&
        /30\s+(calendar\s+)?days/i.test(answer),
    };
  };
  let verdict = assess();
  if (!verdict.grounded) {
    notes.push(`First answer failed grounding check (abstained=${verdict.payload.abstained}, degraded=${verdict.payload.degraded}, answer=${clean(verdict.payload.answer).slice(0, 140)}); retried once via "New chat".`);
    await page.getByRole('button', { name: 'New chat' }).click();
    await page.getByRole('heading', { name: 'Ask a question about your documents' }).waitFor({ timeout: 15000 });
    await submitQuestion();
    await waitForAnswer();
    await waitFor(() => queryPayloads.length >= 2, 15000, 'retried query response');
    verdict = assess();
    if (!verdict.grounded) {
      throw new Error(`Answer still not grounded after retry: ${JSON.stringify(verdict.payload)}`);
    }
  }
  const result = verdict.payload;
  captured.answer = result.answer;
  captured.answerRendered = clean(await page.locator('.answer-markdown').last().innerText());
  captured.confidence = clean(await page.locator('[role="meter"]').last().getAttribute('aria-label'));
  captured.confidenceText = clean(await page.locator('[role="meter"]').last().locator('..').innerText());
  captured.sourcesButton = clean(await page.getByRole('button', { name: /^Sources \(\d+\)$/ }).last().innerText());
  captured.answerFooter = clean(await page.locator('.answer-markdown').last().locator('xpath=../..').innerText());
  captured.traceButton = clean(await page.locator('button[aria-label^="Inspect trace "]').last().innerText());
  captured.traceId = result.trace_id ?? null;
  captured.latencyMs = result.latency_ms ?? null;
  captured.citationCount = result.citations?.length ?? 0;
  captured.degraded = result.degraded;
  captured.abstained = result.abstained;
  await mark(`answer grounded: ${clean(result.answer).slice(0, 110)}`, { hold: false });
  await shot('ask-answer.png');
  await mark('answer hold');

  await page.getByRole('button', { name: /^Sources \(\d+\)$/ }).last().click();
  const drawer = page.getByRole('dialog', { name: 'Sources' });
  await drawer.waitFor({ state: 'visible', timeout: 15000 });
  await drawer.locator('article[data-index]').first().waitFor({ timeout: 15000 });
  await page.waitForTimeout(300); // smooth scroll to the active citation
  captured.sourcesDrawer = clean(await drawer.innerText());
  captured.sourcesCount = await drawer.locator('article[data-index]').count();
  notes.push('Sources drawer: role="button" name /^Sources \\(\\d+\\)$/ opens role="dialog" name="Sources"; articles are article[data-index].');
  await shot('ask-sources.png');
  await mark('sources hold');
  await page.keyboard.press('Escape');
  await drawer.waitFor({ state: 'hidden', timeout: 10000 });

  const nav = page.getByRole('navigation', { name: 'Main navigation' });
  await nav.getByRole('button', { name: 'Documents' }).click();
  await page.getByRole('heading', { name: 'Indexed documents' }).waitFor({ timeout: 30000 });
  await page.waitForFunction(() => document.querySelectorAll('table tbody tr').length > 0, null, { timeout: 30000 });
  captured.documentsSummary = clean(await page.locator('section[aria-labelledby="documents-heading"] p').first().innerText());
  captured.documentsTable = await page.locator('section[aria-labelledby="documents-heading"] table tbody tr').evaluateAll(
    (rows) => rows.map((row) => (row.innerText || '').replace(/\s+/g, ' ').trim()),
  );
  captured.documentsRows = await page.locator('section[aria-labelledby="documents-heading"] table tbody tr').evaluateAll(
    (rows) => rows.map((row) => {
      const cells = Array.from(row.querySelectorAll('td'));
      const text = (index) => (cells[index]?.innerText || '').replace(/\s+/g, ' ').trim();
      return { filename: text(0).split(' ')[0], status: text(3), chunks: text(4) };
    }),
  );
  await shot('documents.png');
  await mark('documents hold');
  await page.evaluate(() => window.scrollTo(0, 280));
  await mark('documents table hold');

  await nav.getByRole('button', { name: 'Evaluation' }).click();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.locator('#dataset-heading').waitFor({ timeout: 30000 });
  await page.getByRole('button', { name: 'Run evaluation' }).waitFor({ timeout: 30000 });
  captured.evaluationDataset = clean(await page.locator('#dataset-heading').innerText());
  captured.evaluationDatasetPanel = clean(await page.locator('#dataset-heading').locator('xpath=..').innerText());
  captured.evaluationProvider = clean(await page.locator('#eval-provider').innerText());
  captured.evaluationConcurrency = clean(await page.locator('#eval-concurrency').innerText());
  captured.evaluationHistory = clean(await page.locator('section[aria-labelledby="history-heading"] p').first().innerText());
  await shot('evaluation.png');
  await mark('evaluation hold');

  await nav.getByRole('button', { name: 'Traces' }).click();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.getByRole('heading', { name: 'Query traces' }).waitFor({ timeout: 30000 });
  await page.waitForFunction(
    (question) => document.querySelectorAll('table tbody tr').length > 0 &&
      document.body.innerText.includes(question),
    QUESTION,
    { timeout: 30000 },
  );
  captured.tracesTable = await page.locator('section[aria-labelledby="traces-heading"] table tbody tr').evaluateAll(
    (rows) => rows.map((row) => (row.innerText || '').replace(/\s+/g, ' ').trim()),
  );
  captured.tracesProvider = clean(await page.locator('section[aria-labelledby="traces-heading"] table tbody tr').first().locator('td').nth(2).innerText());
  captured.tracesFirstRow = await page.locator('section[aria-labelledby="traces-heading"] table tbody tr').first().evaluate((row) => {
    const cells = Array.from(row.querySelectorAll('td'));
    const text = (index) => (cells[index]?.innerText || '').replace(/\s+/g, ' ').trim();
    return {
      query: text(0).split(' tr_')[0],
      trace_id: text(0).split(' ').find((part) => part.startsWith('tr_')) ?? null,
      outcome: text(1),
      provider: text(2),
      confidence: text(3),
      latency: text(4),
      created: text(5),
    };
  });
  captured.tracesVisibleRows = captured.tracesTable.length;
  await shot('traces.png');
  await mark('traces hold');

  // Stretch the recording to the 30–40 s target with small, readable holds.
  while (elapsed() < TARGET_MS - 1200 && elapsed() < 38000) {
    await page.waitForTimeout(900);
    console.log(`[${String(Math.round(elapsed() / 1000)).padStart(3)}s] final hold`);
  }
  notes.push(`Screenshots: 1440x900 CSS viewport at deviceScaleFactor 2 (2880x1800 PNGs); video recorded at 1440x900 with ${PAUSE_MS} ms pauses.`);
} catch (error) {
  failed = error;
  console.error('CAPTURE ERROR:', error);
} finally {
  try {
    await page.close();
    await video.saveAs(path.join(OUT, 'spa-demo.webm'));
    await mark('video saved', { hold: false });
  } catch (error) {
    console.error('VIDEO ERROR:', error);
    failed ||= error;
  }
}

let duration = null;
try {
  const checkContext = await browser.newContext();
  const checkPage = await checkContext.newPage();
  await checkPage.goto(pathToFileURL(path.join(OUT, 'spa-demo.webm')).href);
  await checkPage.waitForFunction(
    () => {
      const element = document.querySelector('video');
      return element && Number.isFinite(element.duration) && element.duration > 0;
    },
    null,
    { timeout: 20000 },
  );
  duration = await checkPage.evaluate(() => document.querySelector('video').duration);
  await checkContext.close();
} catch (error) {
  console.error('VIDEO VERIFY ERROR:', error);
  failed ||= error;
}
await context.close();
await browser.close();
await fs.rm(videoDir, { recursive: true, force: true });

const videoStat = await fs.stat(path.join(OUT, 'spa-demo.webm')).catch(() => null);
frames.push({
  file: 'spa/spa-demo.webm',
  bytes: videoStat?.size ?? null,
  duration_seconds: duration,
});

// Captions are generated from the values actually observed in the UI/API.
const oneLine = (value) => clean(Array.isArray(value) ? value.join(' | ') : value);
const healthCounts = /Documents\s+(\d+)\s+Chunks\s+(\d+)/.exec(captured.healthPanel ?? '') ?? [];
const docRows = (captured.documentsRows ?? [])
  .map((row) => `${row.filename} ${row.chunks} ${row.chunks === '1' ? 'chunk' : 'chunks'} (${row.status})`)
  .join(', ');
const topTrace = captured.tracesFirstRow ?? {};
const captionLines = failed ? [] : [
  '# Nexora SPA demo frames',
  '',
  `- \`spa/ask-empty.png\` — Ask landing state: empty conversation and example prompts "What is the refund window?", "Summarise the key policy obligations.", "Which documents mention data retention?"; Top K Auto (—), filter "All documents"; health Connected / Operational, ${healthCounts[1] ?? '—'} documents and ${healthCounts[2] ?? '—'} chunks, embedder BAAI/bge-small-en-… (v1.5), providers gemini (primary) and mock, version v0.1.0.`,
  `- \`spa/ask-answer.png\` — Question "${QUESTION}"; grounded answer "${oneLine(captured.answer)}"; confidence Medium · ${captured.confidence?.match(/\d+%/)?.[0] ?? '—'}; Sources (${captured.citationCount}); ${Number(captured.latencyMs).toFixed(1)} ms; trace ${captured.traceButton}.`,
  `- \`spa/ask-sources.png\` — Sources drawer open: "${captured.sourcesCount} passage cited in this answer"; citation 1 ${clean(captured.sourcesDrawer).replace(/^Sources \d+ passage cited in this answer \d+ /, '').replace(/ within 30 calendar days of purchase$/, '')} with quote "within 30 calendar days of purchase".`,
  `- \`spa/documents.png\` — Documents page: ${oneLine(captured.documentsSummary)}; all ready — ${docRows}; sidebar total ${healthCounts[1] ?? '—'} documents / ${healthCounts[2] ?? '—'} chunks.`,
  `- \`spa/evaluation.png\` — Evaluation page: ${oneLine(captured.evaluationDatasetPanel)}; ${oneLine(captured.evaluationProvider)}; case limit ${captured.evaluationDataset?.match(/\d+/)?.[0] ?? '—'}, concurrency 1 (sequential); ${oneLine(captured.evaluationHistory)}; no run started.`,
  `- \`spa/traces.png\` — Traces page: ${captured.tracesVisibleRows ?? 0} rows visible; newest "${topTrace.query}" trace ${topTrace.trace_id}, outcome ${topTrace.outcome}, provider ${topTrace.provider}, confidence ${topTrace.confidence}, latency ${topTrace.latency}, created ${topTrace.created}.`,
  `- \`spa/spa-demo.webm\` — Screen recording of the same flow with ~${PAUSE_MS} ms pauses; duration ${duration === null ? 'unknown' : duration.toFixed(2)} s.`,
  '',
];
if (captionLines.length > 0) await fs.writeFile(CAPTIONS, captionLines.join('\n'), 'utf8');

const summary = {
  elapsed_seconds: elapsed() / 1000,
  captured,
  frames,
  selector_adaptations: notes,
  grounded_answer: Boolean(captured.answer && /30\s+(calendar\s+)?days/i.test(captured.answer) && captured.degraded === false && captured.abstained === false),
  error: failed ? String(failed) : null,
};
await fs.writeFile(META, JSON.stringify(summary, null, 2), 'utf8');
console.log('\n=== SPA CAPTURE SUMMARY ===');
console.log(JSON.stringify(summary, null, 2));
if (failed) process.exitCode = 1;
