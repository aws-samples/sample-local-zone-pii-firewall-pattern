// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0
//
// The admin page's word-list panel: one card per list, a chip per word (added words
// marked and removable, words turned off struck through), values rendered as text.
//
// Run:  node --test tests/js/*.test.mjs
// The page's own functions are extracted from admin_ui.html and run in a vm.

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
  constructor(tag) { this.tag = tag; this.className = ''; this.children = []; this._text = ''; this.attrs = {}; this.listeners = {}; }
  appendChild(c) { this.children.push(c); return c; }
  removeChild(c) { this.children = this.children.filter((x) => x !== c); }
  get firstChild() { return this.children[0] || null; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(k, f) { this.listeners[k] = f; }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  all() { return [this, ...this.children.flatMap((c) => (c.all ? c.all() : []))]; }
  find(cls) { return this.all().filter((n) => (' ' + n.className + ' ').includes(' ' + cls + ' ')); }
}

function page() {
  const box = new Node('div');
  const calls = [];
  const ctx = {
    document: { createElement: (t) => new Node(t), createTextNode: (t) => { const n = new Node('#text'); n._text = String(t); return n; } },
    $: (id) => (id === 'wordLists' ? box : new Node('div')),
    wordState: { lists: [] },
    api: async (p, o) => { calls.push({ p, o }); return JSON.parse(o.body ? '{"name":"layer2_label_words","entries":[],"changed":0}' : '{}'); },
    toast: () => {},
    window: { confirm: () => true },
  };
  vm.createContext(ctx);
  vm.runInContext(['h', 'clear', 'wordListSummary', 'wordChip', 'renderWordList', 'renderWordLists',
    'wordListMessage', 'wordListCall', 'toggleWord', 'removeWord']
    .map((n) => (n === 'wordListCall' ? 'async ' : '') + extractFunction(script, n)).join('\n'), ctx);
  return { ctx, box, calls };
}

const LIST = { name: 'layer2_label_words', layer: 'Layer 2', title: 'Form label words', shape: 'word',
  description: 'A label, not a name.', changed: 2,
  entries: [{ word: 'name', source: 'default', enabled: true },
            { word: 'ogrenci', source: 'default', enabled: false },
            { word: '<img src=x onerror=alert(1)>', source: 'admin', enabled: true }] };

test('one card per list with a chip per word', () => {
  const { ctx, box } = page();
  ctx.wordState.lists = [LIST];
  ctx.renderWordLists();
  assert.equal(box.find('card').length, 1);
  const chips = box.find('word-chip');
  assert.equal(chips.length, 3);
  assert.equal(box.find('off').length, 1);
  assert.equal(box.find('admin').length, 1);
  assert.equal(box.find('chip-x').length, 1, 'only an added word can be removed');
  assert.match(box.textContent, /3 words · 1 added · 1 turned off/);
});

test('a word is rendered as text, never as markup', () => {
  const { ctx, box } = page();
  ctx.wordState.lists = [LIST];
  ctx.renderWordLists();
  const added = box.find('admin')[0];
  assert.ok(added.textContent.startsWith('<img src=x onerror=alert(1)>'));
  assert.ok(!added.children.some((c) => c.tag === 'img'));
});

test('reset is off for a list without changes', () => {
  const { ctx } = page();
  const card = ctx.renderWordList({ ...LIST, changed: 0 });
  const reset = card.all().find((n) => n.tag === 'button' && n.textContent === 'Reset to defaults');
  assert.equal(reset.disabled, true);
});

test('turning a word off and removing one call the list endpoints', async () => {
  const { ctx, calls } = page();
  ctx.wordState.lists = [LIST];
  await ctx.toggleWord(LIST, LIST.entries[0]);
  await ctx.removeWord(LIST, LIST.entries[2]);
  assert.equal(calls[0].p, '/admin/word-lists/layer2_label_words/words');
  assert.equal(calls[0].o.method, 'PATCH');
  assert.deepEqual(JSON.parse(calls[0].o.body), { word: 'name', enabled: false });
  assert.equal(calls[1].p, '/admin/word-lists/layer2_label_words/words/remove');
});
