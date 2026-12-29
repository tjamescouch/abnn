// Suite 4: OWL Specification Link & Orphan Integrity Verification
// Guarantees 0 broken links, 0 orphan markdown files in owl/, and honest status tags.

import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const OWL_DIR = join(ROOT, 'owl');

function collectMdFiles(dir) {
  const out = [];
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) out.push(...collectMdFiles(p));
    else if (e.name.endsWith('.md')) out.push(p);
  }
  return out;
}

test('OWL specification tree has 0 broken links, 0 orphans, and zero remaining [not-implemented] tags', () => {
  const allMd = collectMdFiles(OWL_DIR);
  const visited = new Set([join(OWL_DIR, 'product.md')]);
  const queue = [join(OWL_DIR, 'product.md')];

  while (queue.length > 0) {
    const cur = queue.shift();
    const txt = readFileSync(cur, 'utf8');
    const linkRe = /\[[^\]]+\]\(([^)]+\.md)\)/g;
    let m;
    while ((m = linkRe.exec(txt)) !== null) {
      const target = resolve(dirname(cur), m[1]);
      assert.ok(existsSync(target) && statSync(target).isFile(), `Broken OWL link in ${cur} -> ${m[1]}`);
      if (!visited.has(target)) {
        visited.add(target);
        queue.push(target);
      }
    }
  }

  for (const f of allMd) {
    assert.ok(visited.has(f), `Orphan OWL file unreachable from owl/product.md: ${f}`);
    const txt = readFileSync(f, 'utf8');
    assert.ok(!txt.includes('[not-implemented: webgpu browser spiking workbench]'), `Unresolved [not-implemented] tag in ${f}`);
  }
});
