// Render docs/report/report.html to a print-ready A4 PDF using the locally
// installed Chrome (no browser download, no hosted service).
//
// Run from the repository root:  node tools/e2e/render-report.mjs
import { chromium } from 'playwright';
import { promises as fs } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..', '..');
const HTML = path.join(ROOT, 'docs', 'report', 'report.html');
const PDF = path.join(ROOT, 'docs', 'report', 'Nexora-Technical-Report.pdf');

const errors = [];
const browser = await chromium.launch({ channel: 'chrome' });
try {
  const page = await browser.newPage();
  page.on('pageerror', (err) => errors.push(`pageerror: ${err.message}`));
  page.on('console', (msg) => {
    if (msg.type() === 'error') errors.push(`console: ${msg.text()}`);
  });

  await page.goto(pathToFileURL(HTML).href, { waitUntil: 'load' });
  await page.emulateMedia({ media: 'print' });

  const images = await page.evaluate(async () => {
    await document.fonts.ready;
    const imgs = Array.from(document.images);
    await Promise.all(imgs.map((img) => (img.complete ? undefined : new Promise((resolve) => {
      img.addEventListener('load', resolve, { once: true });
      img.addEventListener('error', resolve, { once: true });
    }))));
    return imgs.map((img) => ({
      src: img.getAttribute('src'),
      complete: img.complete,
      naturalWidth: img.naturalWidth,
    }));
  });
  const broken = images.filter((img) => !img.complete || !img.naturalWidth);
  if (broken.length) throw new Error(`unresolved images: ${JSON.stringify(broken)}`);

  await page.pdf({
    path: PDF,
    format: 'A4',
    printBackground: true,
    margin: { top: '18mm', right: '16mm', bottom: '20mm', left: '16mm' },
    displayHeaderFooter: true,
    headerTemplate: '<span></span>',
    footerTemplate: '<div style="width:100%;font:8px \'Segoe UI\',sans-serif;color:#666;text-align:center;"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',
  });

  const stat = await fs.stat(PDF);
  console.log(`Rendered ${path.relative(ROOT, PDF)} — ${stat.size} bytes`);
  console.log(`Images ready: ${images.length}`);
  console.log(errors.length ? `Page errors:\n${errors.join('\n')}` : 'Page errors: none');
} finally {
  await browser.close();
}
