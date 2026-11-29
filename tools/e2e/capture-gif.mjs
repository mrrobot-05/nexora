// Real-browser frame capture for the Nexora SPA demo GIF.
//
// Run:  cd tools/e2e && node capture-gif.mjs
// Frames land in tools/e2e/.frames/ (created/cleared here, removed by gif.py).
// No video recording: an async loop screenshots the live page about every
// 180 ms while a separate, sequential flow drives real UI interactions.
import { chromium } from 'playwright';
import { promises as fs } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..', '..');
const FRAMES = path.join(HERE, '.frames');
const TEMP_BASE = path.join(process.env.LOCALAPPDATA || os.tmpdir(), 'Temp', 'opencode');
const META = path.join(TEMP_BASE, 'nexora-gif-capture.json');
const URL = 'http://127.0.0.1:8000/';
const VIEWPORT = { width: 1280, height: 800 };
const FRAME_MS = 180;
const REFUND_Q = 'What is the refund window?';
const OOS_Q = 'What is the capital of Mongolia?';

const clean = (value) => (value || '').replace(/\s+/g, ' ').trim();
const log = (message) => console.log(`[${String(Math.round((Date.now() - startedAt) / 1000)).padStart(3)}s] ${message}`);
const startedAt = Date.now();

const waitFor = async (predicate, timeoutMs, label) => {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error(`Timed out waiting for ${label}`);
    await page.waitForTimeout(100);
  }
};

// --- fresh temp frames ------------------------------------------------------
await fs.rm(FRAMES, { recursive: true, force: true });
await fs.mkdir(FRAMES, { recursive: true });
await fs.mkdir(TEMP_BASE, { recursive: true });

const browser = await chromium.launch({ channel: 'chrome', headless: true });
const context = await browser.newContext({
  viewport: VIEWPORT,
  deviceScaleFactor: 1,
  locale: 'en-US',
  // deliberately no recordVideo
});
const page = await context.newPage();

// Collect real POST /api/v1/query responses for grounding checks.
const payloads = [];
page.on('response', async (response) => {
  if (response.request().method() === 'POST' && response.url().includes('/api/v1/query')) {
    try {
      payloads.push(await response.json());
    } catch {
      // A non-JSON error response is handled by the UI; the UI wait below fails.
    }
  }
});

// --- frame pump (runs concurrently with the flow) ---------------------------
let captureStop = false;
let captureStarted = false;
let frameNo = 0;
const frameErrors = [];
let captureDone = () => {};
const captureFinished = new Promise((resolve) => { captureDone = resolve; });

const framePump = async () => {
  try {
    while (!captureStop) {
      const iterationStart = Date.now();
      const candidate = frameNo + 1;
      const name = `frame-${String(candidate).padStart(4, '0')}.png`;
      try {
        await page.screenshot({ path: path.join(FRAMES, name), animations: 'disabled' });
        frameNo = candidate; // only advance on success -> no gaps in numbering
      } catch (error) {
        frameErrors.push(String(error));
        try { await fs.rm(path.join(FRAMES, name), { force: true }); } catch { /* ignore */ }
      }
      const remaining = FRAME_MS - (Date.now() - iterationStart);
      if (remaining > 0) await page.waitForTimeout(remaining);
    }
  } finally {
    captureDone();
  }
};

const captured = {};
let failed = null;
try {
  // 1. Load the SPA and wait for the composer.
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  const composer = page.getByRole('textbox', { name: 'Question' });
  await composer.waitFor({ timeout: 60000 });
  await page.getByRole('heading', { name: 'Ask a question about your documents' }).waitFor({ timeout: 60000 });
  log('composer ready; starting frame pump');
  framePump(); // fire-and-forget; awaited in finally
  captureStarted = true;
  await page.waitForTimeout(900); // landing hold

  // 2. Grounded refund answer.
  await composer.click();
  await composer.pressSequentially(REFUND_Q, { delay: 35 }); // visible typing
  await composer.press('Enter');
  await page.waitForFunction(
    () => {
      const pending = (document.body.innerText || '').includes('Retrieving evidence and drafting an answer');
      return !pending && !!document.querySelector('.answer-markdown');
    },
    null,
    { timeout: 90000 },
  );
  await waitFor(() => payloads.length >= 1, 20000, 'refund query response');
  const refund = payloads[0];
  if (refund.abstained === true) {
    throw new Error(`Refund answer abstained: ${clean(refund.answer).slice(0, 180)}`);
  }
  if (refund.degraded === true) {
    throw new Error(`Refund answer degraded: ${clean(refund.answer).slice(0, 180)}`);
  }
  if (!(refund.citations?.length > 0)) {
    throw new Error(`Refund answer has no citation: ${clean(refund.answer).slice(0, 180)}`);
  }
  if (!/30\s+(calendar\s+)?days/i.test(refund.answer || '')) {
    throw new Error(`Refund answer did not mention 30 days: ${clean(refund.answer).slice(0, 180)}`);
  }
  captured.refund = {
    apiAnswer: clean(refund.answer),
    renderedAnswer: clean(await page.locator('.answer-markdown').last().innerText()),
    confidence: clean(await page.locator('[role="meter"]').last().getAttribute('aria-label')),
    citations: refund.citations.length,
    degraded: refund.degraded,
    abstained: refund.abstained,
    validationPassed: refund.validation?.passed,
  };
  log(`grounded answer: ${captured.refund.apiAnswer}`);
  await page.waitForTimeout(2200); // answer + confidence meter hold

  // 3. Sources drawer.
  const sourcesButton = page.getByRole('button', { name: /^Sources \(\d+\)$/ }).last();
  await sourcesButton.click();
  const drawer = page.getByRole('dialog', { name: 'Sources' });
  await drawer.waitFor({ state: 'visible', timeout: 15000 });
  await drawer.locator('article[data-index]').first().waitFor({ timeout: 15000 });
  captured.sourcesButton = clean(await sourcesButton.innerText());
  await page.waitForTimeout(2200); // sources hold
  await page.keyboard.press('Escape');
  await drawer.waitFor({ state: 'hidden', timeout: 10000 });
  log('sources drawer opened and closed');

  // 4. Documents page.
  const nav = page.getByRole('navigation', { name: 'Main navigation' });
  await nav.getByRole('button', { name: 'Documents' }).click();
  // The top bar also has an <h1>Documents</h1>, so target the page heading exactly.
  await page.getByRole('heading', { name: 'Indexed documents' }).waitFor({ timeout: 30000 });
  await page.waitForTimeout(1800); // documents hold
  log('documents page shown');

  // 5. Back to Ask; out-of-scope question must abstain.
  await nav.getByRole('button', { name: 'Ask' }).click();
  const composer2 = page.getByRole('textbox', { name: 'Question' });
  await composer2.waitFor({ timeout: 30000 });
  await composer2.click();
  await composer2.pressSequentially(OOS_Q, { delay: 35 });
  await composer2.press('Enter');
  await page.waitForFunction(
    () => {
      const text = document.body.innerText || '';
      return text.includes('No grounded answer') &&
        text.includes('Nexora could not find enough evidence');
    },
    null,
    { timeout: 90000 },
  );
  await waitFor(() => payloads.length >= 2, 20000, 'out-of-scope query response');
  const outOfScope = payloads[payloads.length - 1];
  if (outOfScope.abstained !== true) {
    throw new Error(`Out-of-scope question did not abstain: ${JSON.stringify(clean(outOfScope.answer))}`);
  }
  captured.abstention = await page.evaluate(() => {
    const paragraph = Array.from(document.querySelectorAll('p')).find((node) =>
      (node.textContent || '').includes('Nexora could not find enough evidence'));
    let box = paragraph || null;
    while (box && !(box.innerText || '').includes('No grounded answer')) box = box.parentElement;
    return box ? box.innerText : paragraph ? paragraph.innerText : '';
  });
  captured.abstention = clean(captured.abstention);
  if (!captured.abstention) throw new Error('Abstention message was present but could not be read');
  log(`abstention: ${captured.abstention}`);
  await page.waitForTimeout(2200); // abstention hold
} catch (error) {
  failed = error;
  console.error('CAPTURE ERROR:', error);
} finally {
  captureStop = true;
  if (captureStarted) await captureFinished;
  await context.close();
  await browser.close();
}

const summary = {
  elapsed_seconds: (Date.now() - startedAt) / 1000,
  frames: frameNo,
  frame_errors: frameErrors.slice(0, 5),
  captured,
  error: failed ? String(failed) : null,
};
await fs.writeFile(META, JSON.stringify(summary, null, 2), 'utf8');
console.log('\n=== GIF FRAME CAPTURE SUMMARY ===');
console.log(JSON.stringify(summary, null, 2));
if (failed) process.exitCode = 1;
