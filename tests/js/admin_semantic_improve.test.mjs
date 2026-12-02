// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0
//
// "Improve" on the Semantic Rules page sends the ids of the selected rules, so the
// Backend generates variations for those rules only.
//
// Run:  node --test tests/js/*.test.mjs
//
// The page's own improveSemantic() is extracted from the inline <script> of
// backend/orchestrator/admin_ui.html and run in a vm context with stubbed api(),
// toast() and renderSemantic(). Synthetic values only.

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
  const start = src.indexOf('async function ' + name + '(') >= 0
    ? src.indexOf('async function ' + name + '(')
    : src.indexOf('function ' + name + '(');
  assert.ok(start >= 0, 'admin_ui.html has no function ' + name);
  let depth = 0;
  for (let i = src.indexOf('{', start); i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}' && --depth === 0) return src.slice(start, i + 1);
  }
  throw new Error('unbalanced function ' + name);
}

function page(rules, reply) {
  const ctx = {
    requests: [],
    toasts: [],
    rendered: 0,
    state: { semantic: { rules: rules.slice() } },
    api: async function (p, opts) { ctx.requests.push({ path: p, opts: opts }); return reply; },
    toast: function (msg, kind) { ctx.toasts.push([msg, kind]); },
    renderSemantic: function () { ctx.rendered += 1; },
    markDemo: function () {},
    demoVariations: function () { return []; },
    JSON: JSON,
    Math: Math,
    Array: Array,
  };
  vm.createContext(ctx);
  vm.runInContext(extractFunction(script, 'improveSemantic'), ctx);
  return ctx;
}

const RULES = [
  { rule_id: 'r_one', example_text: 'appearance near a place', action: 'BLOCK', description: 'd' },
  { rule_id: 'r_two', example_text: 'a call record', action: 'FLAG', description: '' },
];

test('Improve on one rule sends only that rule id', async () => {
  const ctx = page(RULES, { created: 1, rules: [{ rule_id: 'r_new', example_text: 'v' }] });
  await ctx.improveSemantic([RULES[1]]);
  assert.equal(ctx.requests.length, 1);
  const req = ctx.requests[0];
  assert.equal(req.path, '/admin/semantic-rules/improve');
  assert.equal(req.opts.method, 'POST');
  assert.deepEqual(JSON.parse(req.opts.body), { rule_ids: ['r_two'] });
  assert.equal(ctx.state.semantic.rules.length, 3);
  assert.equal(ctx.rendered, 1);
});

test('Improve all sends every listed rule id', async () => {
  const ctx = page(RULES, { created: 0, rules: [] });
  await ctx.improveSemantic(ctx.state.semantic.rules.slice());
  assert.deepEqual(JSON.parse(ctx.requests[0].opts.body), { rule_ids: ['r_one', 'r_two'] });
});

test('Improve with no rules sends no request', async () => {
  const ctx = page([], { created: 0, rules: [] });
  await ctx.improveSemantic([]);
  assert.equal(ctx.requests.length, 0);
  assert.equal(ctx.toasts[0][1], 'err');
});
