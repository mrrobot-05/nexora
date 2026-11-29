// Real-browser E2E capture for the Nexora Streamlit UI.
// Requires the API on :8000 and Streamlit on :8501, Chrome installed locally.
// Run: PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 npm install && npm run capture
import { chromium } from 'playwright';
import { promises as fs } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..', '..');
const OUT = path.join(ROOT, 'docs', 'assets', 'demo');
const SAMPLE = path.join(ROOT, 'data', 'samples', 'pricing-faq.txt');
const URL = 'http://127.0.0.1:8501/';
const VIEWPORT = { width: 1280, height: 800 };
const QUESTION = 'What is the refund window?';
const OUT_OF_SCOPE = 'What is the capital of Mongolia?';
// Pacing for a watchable video: hold each settled UI state long enough to read
// it. Override with CAPTURE_PAUSE_MS (e.g. 0 for no hold, 1800 default).
const PAUSE_MS = Number(process.env.CAPTURE_PAUSE_MS ?? 1800);

const startedAt = Date.now();
const notes = [];
const mark = async (label, { hold = true } = {}) => {
  const elapsed = Date.now() - startedAt;
  console.log(`[${String(Math.round(elapsed / 1000)).padStart(3)}s] ${label}`);
  if (hold && PAUSE_MS > 0) await page.waitForTimeout(PAUSE_MS);
  return elapsed;
};

await fs.mkdir(OUT, { recursive: true });
const tempBase = path.join(process.env.LOCALAPPDATA || os.tmpdir(), 'Temp', 'opencode');
await fs.mkdir(tempBase, { recursive: true });
const videoDir = await fs.mkdtemp(path.join(tempBase, 'nexora-e2e-video-'));

const browser = await chromium.launch({ channel: 'chrome', headless: true });
const context = await browser.newContext({
  viewport: VIEWPORT,
  deviceScaleFactor: 1,
  recordVideo: { dir: videoDir, size: VIEWPORT },
});
const page = await context.newPage();
const video = page.video();
const shot = async (name) => {
  const target = path.join(OUT, name);
  await page.screenshot({ path: target, animations: 'disabled' });
  await mark(`screenshot ${name}`);
};

let failed = null;
try {
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.getByRole('tab', { name: 'Ask' }).waitFor({ timeout: 60000 });
  await page.waitForFunction(() => !!document.querySelector('[data-testid="stChatInputTextArea"]'), null, {
    timeout: 60000,
  });
  await page.waitForTimeout(1200); // allow sidebar counters to settle
  await shot('01-landing.png');

  // --- Documents tab: upload the sample and wait for a real "ready" status ---
  await page.getByRole('tab', { name: 'Documents' }).click();
  await page.locator('[data-testid="stFileUploaderDropzoneInput"]').waitFor({ state: 'attached', timeout: 30000 });
  notes.push('Tabs: [role="tab"] / getByRole("tab"); Streamlit file input is hidden, used setInputFiles.');

  // The toast is transient (~4 s), so poll the DOM at 100 ms rather than rely
  // on a locator that may be queried after it has auto-dismissed. Streamlit's
  // uploader needs a beat after mounting before setInputFiles reaches the API.
  const uploaded = () => page.waitForFunction(
    () => Array.from(document.querySelectorAll('[data-testid="stToast"]'))
      .some((node) => /Uploaded|Already indexed/i.test(node.innerText || '')),
    null,
    { timeout: 20000, polling: 100 },
  );
  await page.waitForTimeout(1200);
  await page.locator('input[type="file"]').setInputFiles(SAMPLE);
  try {
    await uploaded();
  } catch {
    // Rerun can remount the uploader before its handler is live; try once more.
    await page.locator('input[type="file"]').setInputFiles(SAMPLE);
    await uploaded();
  }
  const uploadToast = await page.locator('[data-testid="stToast"]').first().innerText();
  await mark(`upload complete: ${uploadToast.replace(/\s+/g, ' ').trim()}`);

  // Status is rendered into a canvas st.dataframe; the DOM-visible status is
  // the sidebar dot's title attribute. Verify it for every indexed document.
  await page.waitForFunction(
    () => document.querySelectorAll('span[title="ready"]').length >= 5,
    null,
    { timeout: 90000 },
  );
  const readyCount = await page.locator('span[title="ready"]').count();
  notes.push(`Ready state: st.dataframe draws to canvas; verified span[title="ready"] in sidebar (${readyCount} ready dots).`);
  await mark(`ready dots: ${readyCount}`);
  await shot('02-documents.png');

  // --- Ask tab: grounded answer ---
  await page.getByRole('tab', { name: 'Ask' }).click();
  const chatInput = page.locator('[data-testid="stChatInputTextArea"]');
  await chatInput.waitFor({ timeout: 30000 });
  notes.push('Chat input: textarea[data-testid="stChatInputTextArea"], submitted with Enter.');
  await chatInput.fill(QUESTION);
  await chatInput.press('Enter');
  await page.waitForFunction(
    () => document.querySelectorAll('[data-testid="stChatMessage"]').length >= 2,
    null,
    { timeout: 90000 },
  );
  await page.waitForFunction(
    () => !document.querySelector('[data-testid="stSpinner"]'),
    null,
    { timeout: 90000 },
  );
  await page.waitForFunction(
    () => Array.from(document.querySelectorAll('summary')).some((el) => /Sources \(\d+\)/.test(el.innerText)),
    null,
    { timeout: 30000 },
  );
  const answerText = await page.locator('[data-testid="stChatMessage"]').last().innerText();
  if (/The system abstained/.test(answerText)) throw new Error('Grounded question unexpectedly abstained');
  await mark(`answer rendered: ${answerText.split('\n').filter(Boolean).slice(1, 3).join(' | ').slice(0, 120)}`);
  await shot('03-answer.png');

  // --- Expand sources ---
  const sourcesSummary = page.locator('summary').filter({ hasText: 'Sources (' }).first();
  await sourcesSummary.click();
  const sourcesDetails = page.locator('details').filter({ hasText: 'Sources (' }).first();
  await sourcesDetails.waitFor({ state: 'visible' });
  await page.waitForFunction(
    () => Array.from(document.querySelectorAll('details')).some((d) => d.open && /Sources \(\d+\)/.test(d.innerText)),
    null,
    { timeout: 30000 },
  );
  await sourcesDetails.scrollIntoViewIfNeeded();
  notes.push('Expanders: native <details>/<summary> filtered by text ("Sources (", "Trace"), not buttons.');
  await mark('sources expanded');
  await shot('04-citations.png');

  // --- Out-of-scope question: real abstention ---
  // Collapse the previous turn's open expanders so the abstention is unobscured.
  for (const summary of await page.locator('details[open] > summary').all()) {
    try { await summary.click(); } catch { /* element may have rerendered */ }
  }
  await chatInput.fill(OUT_OF_SCOPE);
  await chatInput.press('Enter');
  await page.waitForFunction(
    () => document.querySelectorAll('[data-testid="stChatMessage"]').length >= 4,
    null,
    { timeout: 90000 },
  );
  await page.waitForFunction(
    () => {
      const messages = document.querySelectorAll('[data-testid="stChatMessage"]');
      const last = messages[messages.length - 1];
      return last && /The system abstained/.test(last.innerText || '');
    },
    null,
    { timeout: 60000 },
  );
  const lastMessage = page.locator('[data-testid="stChatMessage"]').last();
  await lastMessage.scrollIntoViewIfNeeded();
  await page.waitForTimeout(500);
  await mark('abstention rendered');
  await shot('05-abstention.png');

  // --- Trace detail: load via the real button, then re-expand after rerun ---
  const traceSummary = page.locator('summary').filter({ hasText: 'Trace' }).last();
  await traceSummary.click();
  const loadTrace = page.getByRole('button', { name: 'Load trace' }).last();
  await loadTrace.click();
  // The button triggers st.rerun(), which collapses expanders; wait for the
  // chart/validation to be present before reopening the trace from session state.
  await page.waitForFunction(
    () => /Validation|duration_ms/.test(document.body.innerText),
    null,
    { timeout: 90000 },
  );
  await page.waitForTimeout(1200);
  const reopened = page.locator('summary').filter({ hasText: 'Trace' }).last();
  await reopened.click();
  await page.waitForFunction(
    () => Array.from(document.querySelectorAll('details')).some((d) => d.open && /duration_ms|Validation/.test(d.innerText)),
    null,
    { timeout: 30000 },
  );
  const traceOpen = await page.evaluate(() =>
    Array.from(document.querySelectorAll('details')).some((d) => d.open && /duration_ms|Validation/.test(d.innerText)),
  );
  notes.push(`Trace: "Load trace" button triggers rerun; re-expanded last <details> (detail present: ${traceOpen}).`);
  // Scrolling is cosmetic; Streamlit may detach the node mid-rerun, so do it
  // against a live DOM snapshot rather than a locator that waits for stability.
  await page.evaluate(() => {
    const details = Array.from(document.querySelectorAll('details'))
      .filter((el) => el.open && /Validation/.test(el.innerText || ''));
    details[details.length - 1]?.scrollIntoView({ block: 'nearest' });
  }).catch(() => {});
  await mark(`trace detail reachable: ${traceOpen}`);
  await shot('06-trace.png');
} catch (error) {
  failed = error;
  console.error('CAPTURE ERROR:', error);
} finally {
  try {
    await page.close();
    await video.saveAs(path.join(OUT, 'demo.webm'));
    await mark('video saved', { hold: false });
  } catch (error) {
    console.error('VIDEO ERROR:', error);
    failed ||= error;
  }
  await context.close();
  await browser.close();
  await fs.rm(videoDir, { recursive: true, force: true });
}

const summary = {
  elapsed_seconds: (Date.now() - startedAt) / 1000,
  outputs: await Promise.all(
    ['01-landing.png', '02-documents.png', '03-answer.png', '04-citations.png', '05-abstention.png', '06-trace.png', 'demo.webm']
      .map(async (name) => {
        try {
          const stat = await fs.stat(path.join(OUT, name));
          return { file: path.join(OUT, name), bytes: stat.size };
        } catch {
          return { file: path.join(OUT, name), bytes: null };
        }
      }),
  ),
  selector_adaptations: notes,
  error: failed ? String(failed) : null,
};
console.log('\n=== CAPTURE SUMMARY ===');
console.log(JSON.stringify(summary, null, 2));
if (failed) process.exitCode = 1;
