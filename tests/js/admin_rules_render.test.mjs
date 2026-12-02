// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0
//
// The expanded "Rules" panel under an entity row lists that type's custom
// patterns, allowlist values and semantic rules (each with a switch and Delete) and
// the labels that map onto it.
//
// Run:  node --test tests/js/*.test.mjs
//
// The admin page's own functions are extracted from the inline <script> of
// backend/orchestrator/admin_ui.html and run in a vm context against a small DOM
// stub, so the test exercises the shipped code. Synthetic values only.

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

const NEEDED = ['h', 'clear', 'fmtTs', 'rulesForType', 'ruleSwitch', 'ruleMeta',
  'buildDescriptionField', 'buildRulesPanel', 'buildLabelChips'];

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
  constructor(tag) {
    this.tag = tag; this.className = ''; this.children = []; this._text = '';
    this.attrs = {}; this.listeners = {};
  }
  appendChild(c) { this.children.push(c); c.parent = this; return c; }
  removeChild(c) { this.children = this.children.filter((x) => x !== c); }
  get firstChild() { return this.children[0] || null; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  fire(ev) { (this.listeners[ev] || []).forEach((fn) => fn({ target: this })); }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  all() { return [this, ...this.children.flatMap((c) => c.all())]; }
  find(cls) { return this.all().filter((n) => (' ' + n.className + ' ').includes(' ' + cls + ' ')); }
  byTag(tag) { return this.all().filter((n) => n.tag === tag); }
}

function page() {
  const ctx = {
    document: {
      createElement: (t) => new Node(t),
      createTextNode: (t) => { const n = new Node('#text'); n._text = String(t); return n; },
    },
  };
  vm.createContext(ctx);
  vm.runInContext(NEEDED.map((n) => extractFunction(script, n)).join('\n'), ctx);
  return ctx;
}

// Rows as the four admin endpoints return them.
const SOURCES = {
  patterns: [
    { id: 7, entity_type: 'NAME', kind: 'literal', pattern: 'Z*****', enabled: true,
      source: 'review item #12, Layer 2 OUTPUT', created_by: 'admin@example.com', created_at: 1761900000000,
      description: "a staff member's name; refer to it as the staff name", description_source: 'suggested' },
    { id: 8, entity_type: 'NAME', kind: 'regex', pattern: '\\bDr\\.\\s\\w+', enabled: false, source: 'manual',
      description: "a physician's name; refer to it as the physician", description_source: 'admin' },
    { id: 9, entity_type: 'PHONE', kind: 'regex', pattern: '\\d{4}', enabled: true },
  ],
  allow: [
    { id: 3, type: 'NAME', text_masked: 'A*****', enabled: true, reason: 'manual', created_by: 'admin@example.com' },
    { id: 4, type: null, text_masked: 'X**', enabled: true },
  ],
  semantic: [
    { rule_id: 'r1', entity_type: 'NAME', example_text: 'a description of a person', action: 'BLOCK', enabled: true,
      term_description: "a person's name; refer to it as the name", term_description_source: 'default' },
    { rule_id: 'r2', entity_type: null, example_text: 'unfiled', action: 'FLAG', enabled: true },
  ],
  labels: {
    NAME: { gliner: ['person', 'first name'], guardrail: ['NAME'], alias: ['FIRST_NAME', 'SURNAME'],
            admin_alias: ['PATIENT_FULL_NAME'] },
    PHONE: { gliner: ['phone number'], alias: [], admin_alias: [] },
  },
};

function recorder() {
  const calls = [];
  const names = ['togglePattern', 'deletePattern', 'addPattern', 'toggleAllow', 'deleteAllow',
    'addAllow', 'toggleSemantic', 'deleteSemantic', 'removeAlias', 'describePattern',
    'describeSemantic'];
  const actions = {};
  names.forEach((n) => { actions[n] = (...args) => calls.push([n, ...args]); });
  return { calls, actions };
}

test('rulesForType picks only the rows filed under the type', () => {
  const ctx = page();
  const r = ctx.rulesForType('NAME', SOURCES);
  assert.deepEqual(r.patterns.map((p) => p.id), [7, 8]);
  assert.deepEqual(r.allow.map((a) => a.id), [3]);
  assert.deepEqual(r.semantic.map((s) => s.rule_id), ['r1']);
  assert.equal(r.count, 4);
  assert.equal(ctx.rulesForType('EMAIL', SOURCES).count, 0);
  assert.equal(ctx.rulesForType('NAME', undefined).count, 0);
});

test('the panel lists each rule with its source, a switch and Delete', () => {
  const ctx = page();
  const { calls, actions } = recorder();
  const panel = ctx.buildRulesPanel({ entity_type: 'NAME' }, ctx.rulesForType('NAME', SOURCES), actions);
  const text = panel.textContent;
  assert.match(text, /literal: Z\*\*\*\*\*/);
  assert.match(text, /review item #12, Layer 2 OUTPUT · admin@example\.com/);
  assert.match(text, /A\*\*\*\*\*/);
  assert.match(text, /a description of a person/);
  assert.doesNotMatch(text, /\\d\{4\}/);          // PHONE's pattern is not under NAME
  assert.doesNotMatch(text, /unfiled/);

  const items = panel.find('rp-item');
  assert.equal(items.length, 4);                  // 2 patterns, 1 allowlist, 1 semantic
  assert.equal(panel.find('off').length, 1);      // pattern 8 is disabled
  const boxes = panel.byTag('input').filter((n) => n.attrs.type === 'checkbox');
  assert.equal(boxes.length, 4);
  assert.deepEqual(boxes.map((b) => b.checked), [true, false, true, true]);

  boxes[1].checked = true; boxes[1].fire('change');
  boxes[2].checked = false; boxes[2].fire('change');
  boxes[3].checked = false; boxes[3].fire('change');
  const deletes = panel.byTag('button').filter((b) => b.textContent === 'Delete');
  assert.equal(deletes.length, 4);
  deletes[0].fire('click');
  assert.deepEqual(calls.map((c) => [c[0], c[1].id || c[1].rule_id, c[2]]), [
    ['togglePattern', 8, true], ['toggleAllow', 3, false], ['toggleSemantic', 'r1', false],
    ['deletePattern', 7, undefined]]);
});

test('Add pattern and Add allowlist value are pre-typed to the row', () => {
  const ctx = page();
  const { calls, actions } = recorder();
  const panel = ctx.buildRulesPanel({ entity_type: 'NAME' }, ctx.rulesForType('NAME', SOURCES), actions);
  const [kind] = panel.byTag('select');
  const texts = panel.byTag('input').filter((n) => n.attrs.type === 'text');
  kind.value = 'regex'; texts[0].value = '\\bDr\\.';
  texts[1].value = 'Ankara';
  panel.byTag('button').find((b) => b.textContent === 'Add pattern').fire('click');
  panel.byTag('button').find((b) => b.textContent === 'Add allowlist value').fire('click');
  assert.deepEqual(calls, [['addPattern', 'NAME', 'regex', '\\bDr\\.'], ['addAllow', 'NAME', 'Ankara']]);
});

test('labels are shown per source and only admin aliases can be removed', () => {
  const ctx = page();
  const { calls, actions } = recorder();
  const sec = ctx.buildLabelChips('NAME', SOURCES.labels.NAME, actions);
  const text = sec.textContent;
  for (const s of ['GLiNER', 'person', 'first name', 'Bedrock Guardrail', 'Built-in aliases',
                   'SURNAME', 'Admin aliases', 'PATIENT_FULL_NAME']) {
    assert.ok(text.includes(s), s);
  }
  const removers = sec.byTag('button');
  assert.equal(removers.length, 1);               // built-in labels have no remove button
  removers[0].fire('click');
  assert.deepEqual(calls, [['removeAlias', 'PATIENT_FULL_NAME']]);
  assert.match(ctx.buildLabelChips('EMAIL', {}, actions).textContent, /No labels\./);
});

test('each pattern and semantic rule shows its description with Accept and Edit', () => {
  const ctx = page();
  const { calls, actions } = recorder();
  const panel = ctx.buildRulesPanel({ entity_type: 'NAME' }, ctx.rulesForType('NAME', SOURCES), actions);
  const fields = panel.find('td-desc');
  assert.equal(fields.length, 3);                 // 2 patterns, 1 semantic rule
  assert.match(fields[0].textContent, /staff name.*Suggested.*Accept.*Edit/);
  assert.doesNotMatch(fields[1].textContent, /Suggested|Accept/);  // accepted: Edit only
  assert.match(fields[2].textContent, /Default.*Accept/);
  fields[0].byTag('button').find((b) => b.textContent === 'Accept').fire('click');
  fields[2].byTag('button').find((b) => b.textContent === 'Accept').fire('click');
  assert.deepEqual(calls.map((c) => [c[0], c[1].id || c[1].rule_id, c[2]]), [
    ['describePattern', 7, "a staff member's name; refer to it as the staff name"],
    ['describeSemantic', 'r1', "a person's name; refer to it as the name"]]);
});

test('Edit turns the description into a field that saves the typed text', () => {
  const ctx = page();
  const saved = [];
  const field = ctx.buildDescriptionField({ description: 'a code; refer to it as the code',
    description_source: 'suggested' }, (t) => saved.push(t), 'pattern 1');
  field.byTag('button').find((b) => b.textContent === 'Edit').fire('click');
  const [input] = field.byTag('input');
  assert.equal(input.value, 'a code; refer to it as the code');
  input.value = 'a ward code; refer to it as the ward';
  field.byTag('button').find((b) => b.textContent === 'Save').fire('click');
  assert.deepEqual(saved, ['a ward code; refer to it as the ward']);
  field.byTag('button').find((b) => b.textContent === 'Cancel').fire('click');
  assert.equal(field.byTag('input').length, 0);
});

test('an empty description offers Edit only', () => {
  const ctx = page();
  const field = ctx.buildDescriptionField({ description: '', description_source: 'default' }, () => {}, 'x');
  assert.match(field.textContent, /No description\./);
  assert.deepEqual(field.byTag('button').map((b) => b.textContent), ['Edit']);
});
