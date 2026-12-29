// Suite 3: Headless Chrome Workbench DOM, Accessibility, Bundle Budget & WebGPU-vs-CPU Flat-Buffer Parity
// Verifies owl/behaviors/spike-and-plasticity-verification.md steps 3 & 5 and owl/constraints.md:
//   - viewer/ + sel/ total deployable asset size strictly < 1 MB (zero 56 MB raw MNIST ubyte fetches!)
//   - 0 console errors / uncaught rejections across all views, scope modes, and 5 tasks
//   - Live canvas rendering (non-blank phosphor ink) and simulation clock progression
//   - [data-population] (4) and [data-synapse-group] (5) ARIA keyboard controls & immediate +REWARD / -PUNISH dopamine excursion
//   - WebGPU WGSL vs deterministic CPU flat-buffer parity (matching weights, [wMin, wMax] bounds, 0 NaNs, 1M-synapse pass timing)

import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { spawn, execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');

function findChrome() {
  if (process.env.CHROME && existsSync(process.env.CHROME)) return process.env.CHROME;
  for (const name of ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser']) {
    try {
      const p = execFileSync('which', [name], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
      if (p && existsSync(p)) return p;
    } catch {}
  }
  const macChrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
  if (existsSync(macChrome)) return macChrome;
  return null;
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.json': 'application/json; charset=utf-8',
  '.sel': 'text/plain; charset=utf-8',
};

function dirBytes(dirPath) {
  let total = 0;
  for (const entry of readdirSync(dirPath, { withFileTypes: true })) {
    const p = join(dirPath, entry.name);
    if (entry.isDirectory()) total += dirBytes(p);
    else total += statSync(p).size;
  }
  return total;
}

test('Pages bundle budget (viewer/ + sel/) is strictly < 1 MB and never references raw 56 MB MNIST ubyte blobs', () => {
  const viewerBytes = dirBytes(join(ROOT, 'viewer'));
  const selBytes = dirBytes(join(ROOT, 'sel'));
  const totalBytes = viewerBytes + selBytes;

  assert.ok(totalBytes < 1024 * 1024, `Expected viewer/ + sel/ < 1 MB, got ${totalBytes} bytes`);

  for (const entry of readdirSync(join(ROOT, 'viewer'))) {
    const p = join(ROOT, 'viewer', entry);
    if (statSync(p).isFile()) {
      const txt = readFileSync(p, 'utf8');
      assert.ok(!txt.includes('idx3-ubyte') && !txt.includes('idx1-ubyte'), `Forbidden raw MNIST ubyte reference in ${entry}`);
    }
  }
});

test('Headless Chrome: 0 console errors, ARIA controls, dopamine excursion, and WebGPU-vs-CPU flat-buffer parity', async (t) => {
  const chromeBin = findChrome();
  if (!chromeBin) {
    t.skip('Chrome binary not available');
    return;
  }

  let report = null;
  let resolveReport;
  const reportPromise = new Promise((res) => { resolveReport = res; });
  const requestedPaths = [];

  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (req.method === 'POST' && urlPath === '/report') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        report = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        res.writeHead(204);
        res.end();
        resolveReport(report);
      });
      return;
    }

    requestedPaths.push(urlPath);
    const rel = urlPath === '/' ? 'viewer/index.html' : urlPath.replace(/^\/+/, '');
    const filePath = resolve(ROOT, rel);
    if (!filePath.startsWith(ROOT) || !existsSync(filePath) || statSync(filePath).isDirectory()) {
      res.writeHead(404);
      res.end('Not found');
      return;
    }
    res.writeHead(200, { 'Content-Type': MIME[extname(filePath)] || 'application/octet-stream' });
    res.end(readFileSync(filePath));
  });

  await new Promise((res) => server.listen(0, '127.0.0.1', res));
  const port = server.address().port;
  const userDir = mkdtempSync(join(tmpdir(), 'abnn-chrome-'));

  const extraFlags = process.env.ABNN_SOFTWARE_GPU
    ? ['--no-sandbox', '--use-webgpu-adapter=swiftshader', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']
    : ['--no-sandbox'];

  const proc = spawn(
    chromeBin,
    [
      '--headless=new',
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-background-timer-throttling',
      '--enable-unsafe-webgpu',
      ...extraFlags,
      `--user-data-dir=${userDir}`,
      `http://127.0.0.1:${port}/tests/harness.html`,
    ],
    { stdio: 'ignore' }
  );

  try {
    let timerId;
    const timeout = new Promise((_, rej) => {
      timerId = setTimeout(() => rej(new Error('Headless Chrome timed out after 45s')), 45000);
      timerId.unref?.();
    });
    const got = await Promise.race([reportPromise, timeout]);
    clearTimeout(timerId);

    assert.equal(got.ok, true, `Harness failed: ${got.error || JSON.stringify(got.errors)}`);
    assert.deepEqual(got.errors, [], `Expected 0 console/page errors, got: ${JSON.stringify(got.errors)}`);
    assert.ok(got.ticksAdvanced >= 2, `Expected simulation clock to advance, got +${got.ticksAdvanced}`);
    assert.equal(got.popCount, 4);
    assert.equal(got.synCount, 5);
    assert.equal(got.popAriaOk, true);
    assert.equal(got.synAriaOk, true);

    // Live #ledger banner and #popMeta-* firing rate DOM readouts must update cleanly (never stuck at '— syn' or all 0.0 Hz!)
    const expectedSynStr = got.nSynapses.toLocaleString();
    assert.ok(
      got.ledgerText?.includes(`${expectedSynStr} syn`) && !got.ledgerText.includes('— FPS'),
      `Expected #ledger to show "${expectedSynStr} syn · <N> FPS", got: ${JSON.stringify(got.ledgerText)}`
    );
    const totalPopHz =
      (got.popMetaHz?.input || 0) +
      (got.popMetaHz?.output || 0) +
      (got.popMetaHz?.hidExc || 0) +
      (got.popMetaHz?.hidInh || 0);
    assert.ok(
      (got.popMetaHz?.input || 0) > 0 && totalPopHz > 1.0,
      `Expected live non-zero firing rates in #popMeta-*, got: ${JSON.stringify(got.popMetaHz)}`
    );

    // +REWARD increases dopamine immediately; -PUNISH decreases it immediately
    assert.ok(
      got.dopamineExcursion.rAfterReward > got.dopamineExcursion.rBefore + 0.8,
      `Expected +REWARD dopamine jump: ${JSON.stringify(got.dopamineExcursion)}`
    );
    assert.ok(
      got.dopamineExcursion.rAfterPunish < got.dopamineExcursion.rAfterReward - 0.7,
      `Expected -PUNISH dopamine drop: ${JSON.stringify(got.dopamineExcursion)}`
    );

    // Non-blank canvas phosphor ink across all 3 canvases
    assert.ok(got.canvasInk.inkSheet > 200, `Primary cortical sheet canvas blank (${got.canvasInk.inkSheet})`);
    assert.ok(got.canvasInk.inkScope > 200, `Phosphor scope canvas blank (${got.canvasInk.inkScope})`);
    assert.ok(got.canvasInk.inkTask > 100, `Task arena canvas blank (${got.canvasInk.inkTask})`);

    // Zero network requests to abnn/datasets/mnist
    assert.ok(
      requestedPaths.every((p) => !p.includes('datasets/mnist')),
      `Browser must never fetch raw abnn/datasets/mnist files: ${requestedPaths.join(', ')}`
    );

    console.log(
      `  [Workbench DOM] activeBackend=${got.activeBackend} · ledger="${got.ledgerText}" · ` +
      `popHz=${JSON.stringify(got.popMetaHz)}`
    );
    // WebGPU WGSL vs CPU flat-buffer parity check (when WebGPU adapter is available on machine)
    if (got.gpuParity?.available) {
      assert.equal(got.gpuParity.nanCount, 0, 'Zero NaN/Inf values allowed in WebGPU buffers');
      assert.equal(got.gpuParity.outOfBoundsCount, 0, 'All WebGPU weights must stay clamped in [wMin, wMax]');
      assert.ok(
        got.gpuParity.maxWeightDiff < 1e-4,
        `Expected deterministic WebGPU WGSL vs CPU weight parity < 1e-4, got ${got.gpuParity.maxWeightDiff}`
      );
      assert.ok(
        got.gpuParity.maxVoltDiff < 1e-3,
        `Expected deterministic WebGPU WGSL vs CPU membrane voltage parity < 1e-3, got ${got.gpuParity.maxVoltDiff}`
      );
      console.log(
        `  [WebGPU Verified] Adapter="${got.gpuParity.adapter}" · max|Δw|=${got.gpuParity.maxWeightDiff.toExponential(2)} · ` +
        `max|ΔV|=${got.gpuParity.maxVoltDiff.toExponential(2)} · 1M-synapse pass=${got.gpuParity.msPerPass1M.toFixed(2)} ms`
      );
    } else {
      console.log(`  [CPU Worker Fallback Verified] activeBackend=${got.activeBackend}, nSynapses=${got.nSynapses}`);
    }
  } finally {
    proc.kill('SIGTERM');
    await new Promise((res) => proc.once('exit', res));
    server.close();
    try {
      rmSync(userDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
    } catch {}
  }
});
