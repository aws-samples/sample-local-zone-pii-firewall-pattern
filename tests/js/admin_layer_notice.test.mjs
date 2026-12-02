// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0
//
// The read-only notice above the Entity Policies table: the page sets Layer 1; Layer 2
// (the guardrail id, version and blocked types) and Layer 3 (the system prompt) have
// their own rules and are reviewed separately.
//
// Run:  node --test tests/js/*.test.mjs
//
// The page's own functions are extracted from the inline <script> of
// backend/orchestrator/admin_ui.html and run in a vm context against a small DOM stub.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const html = readFileSync(path.join(here, '..', '..', 'backend', 'orchestrator', 'admin_ui.html'), 'utf8');
const script = [...html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/g)]
  .map((m) => m[1]).sort((a, b) => b.length - a.length)[0];

function extractFunction(src, name) {
  const start = src.indexOf('function ' + name + '(');
  assert.ok(start >= 0, 'admin_ui.html has no function ' + name);
  let depth = 0;
  for (let i = src.indexOf('{', start); i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}' && --depth === 0) return src.slice(start, i + 1);
  }
  throw new Error('unbalanced function ' + name);
}

class Node {
  constructor(tag) { this.tag = tag; this.className = ''; this.children = []; this._text = ''; this.attrs = {}; }
  appendChild(c) { this.children.push(c); return c; }
  removeChild(c) { this.children = this.children.filter((x) => x !== c); }
  get firstChild() { return this.children[0] || null; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener() {}
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  all() { return [this, ...this.children.flatMap((c) => c.all())]; }
  find(cls) { return this.all().filter((n) => (' ' + n.className + ' ').includes(' ' + cls + ' ')); }
}

function page() {
  const ctx = {
    document: {
      createElement: (t) => new Node(t),
      createTextNode: (t) => { const n = new Node('#text'); n._text = String(t); return n; },
    },
  };
  vm.createContext(ctx);
  vm.runInContext(['h', 'buildLayerNotice'].map((n) => extractFunction(script, n)).join('\n'), ctx);
  return ctx;
}

const LAYERS = {
  layer2: {
    name: 'Amazon Bedrock Guardrails', enabled: true, guardrail_id: 'gr-example123',
    guardrail_version: 'DRAFT', action: 'BLOCK',
    blocked_pii_types: ['NAME', 'ADDRESS', 'EMAIL'],
    blocked_regexes: ['turkish-tc-kimlik', 'turkish-phone'],
    configured_in: 'the stack template (infra/pii-firewall-stack.yaml) or the Amazon Bedrock console',
  },
  layer3: { name: 'Model system prompt', configured_in: 'backend/config/system_prompt.txt' },
};

test('the notice names Layer 1 and shows the guardrail id, version and blocked types', () => {
  const notice = page().buildLayerNotice(LAYERS);
  const text = notice.textContent;
  assert.match(text, /These settings control Layer 1: how each type is redacted in the Local Zone before anything leaves it\./);
  assert.equal(notice.find('l2-id')[0].textContent, 'gr-example123');
  assert.equal(notice.find('l2-version')[0].textContent, 'DRAFT');
  assert.equal(notice.find('l2-types')[0].textContent, 'NAME, ADDRESS, EMAIL');
  assert.equal(notice.find('l2-regexes')[0].textContent, 'turkish-tc-kimlik, turkish-phone');
  assert.match(text, /Layer 2, Amazon Bedrock Guardrails .*has its own sensitive-information rules/);
  assert.match(text, /infra\/pii-firewall-stack\.yaml\) or the Amazon Bedrock console, and are reviewed separately/);
  assert.match(text, /Layer 3, the model\u2019s system prompt, has its own instructions\. They are configured in backend\/config\/system_prompt\.txt, and are reviewed separately/);
});

test('without live data the notice still states the three points', () => {
  const text = page().buildLayerNotice(null).textContent;
  assert.match(text, /These settings control Layer 1/);
  assert.match(text, /guardrail not available, version not available/);
  assert.match(text, /reviewed separately from this page\.$/);
});

test('a stack without a guardrail says Layer 2 is off', () => {
  const layers = { layer2: { guardrail_id: null, guardrail_version: 'DRAFT' }, layer3: {} };
  const notice = page().buildLayerNotice(layers);
  assert.equal(notice.find('l2-id')[0].textContent, 'not configured, Layer 2 is off');
});

test('values are text, never markup', () => {
  const layers = { layer2: { guardrail_id: '<img src=x onerror=alert(1)>', blocked_pii_types: ['<b>X</b>'] } };
  const notice = page().buildLayerNotice(layers);
  assert.ok(notice.all().every((n) => n.tag !== 'img' && n.tag !== 'b'));
  assert.equal(notice.find('l2-id')[0].textContent, '<img src=x onerror=alert(1)>');
});
