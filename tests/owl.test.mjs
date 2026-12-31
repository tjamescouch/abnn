// Suite 4: OWL Specification Link, Orphan & SEL->TeX House-Rule Verification
// Guarantees 0 broken links, 0 orphan markdown files in owl/, honest status tags,
// and that every fenced .sel block in README.md or owl/ has a rendered math TeX block right above it.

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

test('OWL specification tree has 0 broken links, 0 orphans, and zero remaining [not-implemented] workbench tags', () => {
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

test('Every fenced .sel block in README.md and owl/ has its rendered math TeX equation block right above it (SEL -> TeX)', () => {
  const mdFiles = [join(ROOT, 'README.md'), ...collectMdFiles(OWL_DIR)];
  const fenceRe = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  let totalSelBlocks = 0;

  for (const file of mdFiles) {
    const txt = readFileSync(file, 'utf8');
    const blocks = [];
    let m;
    while ((m = fenceRe.exec(txt)) !== null) {
      blocks.push({
        lang: m[1].trim().toLowerCase(),
        body: m[2],
        start: m.index,
        end: m.index + m[0].length,
      });
    }

    for (let i = 0; i < blocks.length; i++) {
      if (blocks[i].lang === 'sel') {
        totalSelBlocks++;
        assert.ok(i > 0 && blocks[i - 1].lang === 'math', `Missing preceding \`\`\`math TeX block above \`\`\`sel block #${i + 1} in ${file}`);
        const between = txt.slice(blocks[i - 1].end, blocks[i].start).trim();
        assert.equal(between, '', `Expected \`\`\`math block directly above \`\`\`sel block in ${file}, found intervening text: ${JSON.stringify(between)}`);
        assert.ok(blocks[i - 1].body.trim().length > 10, `Empty \`\`\`math TeX block above \`\`\`sel in ${file}`);
      }
    }
  }

  assert.ok(totalSelBlocks >= 4, `Expected at least 4 documented SEL->TeX blocks across README.md and owl/, found ${totalSelBlocks}`);
});
