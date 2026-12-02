// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0
//
// A reloaded chat session renders each stored turn with the same badge,
// block warning and mask / tokenize notices as the live turn.
//
// Run:  node --test tests/js/*.test.mjs
//
// The chat page's own render functions are extracted from the inline <script> of
// backend/orchestrator/chat_ui.html and run in a vm context against a tiny DOM
// stub, so the test exercises the shipped code, not a copy. Synthetic values only.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const html = readFileSync(path.join(here, '..', '..', 'backend', 'orchestrator', 'chat_ui.html'), 'utf8');
const script = [...html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/g)]
  .map((m) => m[1]).sort((a, b) => b.length - a.length)[0];

const NEEDED = ['scrollToBottom', 'appendMessage', 'appendUserMessage', 'buildChips',
  'distinctTypes', 'showBlockedWarning', 'showTokenizeNotice', 'showMaskNotice',
  'showRestoredNotice', 'buildChipsFromCounts', 'documentSeparator', 'userPart',
  'appendAssistantMessage', 'loadReplyPicture',
  'renderTurn', 'turnFromChatResponse', 'turnsFromStoredMessages'];

function extractFunction(src, name) {
  const start = src.indexOf('function ' + name + '(');
  assert.ok(start >= 0, 'chat_ui.html has no function ' + name);
  let depth = 0;
  for (let i = src.indexOf('{', start); i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}' && --depth === 0) return src.slice(start, i + 1);
  }
  throw new Error('unbalanced function ' + name);
}

class Node {
  constructor(tag) { this.tag = tag; this.className = ''; this.children = []; this._text = ''; }
  appendChild(c) { this.children.push(c); c.parent = this; return c; }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this); }
  setAttribute() {}
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  set innerHTML(v) { this._text = ''; }
  all() { return [this, ...this.children.flatMap((c) => c.all())]; }
  find(cls) { return this.all().filter((n) => (' ' + n.className + ' ').includes(' ' + cls + ' ')); }
}

function page() {
  const thread = new Node('div');
  const ctx = {
    document: { createElement: (t) => new Node(t), createTextNode: (t) => { const n = new Node('#text'); n._text = String(t); return n; } },
    fetches: [],
    fetch: async (url) => { ctx.fetches.push(url);
      return { ok: url.startsWith('/sessions/'), blob: async () => ({ type: 'image/png' }) }; },
    Blob: class { constructor(parts, opts) { this.type = opts.type; } },
    URL: { createObjectURL: () => 'blob:local-1' },
    threadEl: thread,
    messagesEl: { scrollTop: 0, scrollHeight: 0 },
  };
  vm.createContext(ctx);
  vm.runInContext("const API_BASE = ''; const PICTURE_URL_RE = /^\\/sessions\\/([0-9A-Za-z-]{1,80})\\/pictures\\/([0-9a-f]{8,64})$/;\n"
    + NEEDED.map((n) => (n === 'loadReplyPicture' ? 'async ' : '') + extractFunction(script, n)).join('\n'), ctx);
  return { ctx, thread };
}

// Rows as GET /sessions/{id}/messages returns them.
const STORED = [
  { role: 'user', content: 'my id is 10000000146', action_taken: 'BLOCK', was_blocked: true,
    pii_detected: [{ type: 'TC_KIMLIK', action: 'block', start: 9, end: 20 }],
    blocked_layer: 'L1', blocked_reason: 'Blocked by Layer 1 (policy BLOCK on TC_KIMLIK); nothing was sent to the model',
    blocked_types: ['TC_KIMLIK'], masked_count: 0, tokenized_count: 0 },
  { role: 'assistant', content: 'Your request could not be processed', pii_detected: [] },
  { role: 'user', content: 'Hello I am *****', action_taken: 'MASK', was_blocked: false,
    pii_detected: [{ type: 'FIRST_NAME', action: 'mask', start: 11, end: 16 }],
    blocked_layer: null, blocked_reason: null, blocked_types: [], masked_count: 1, tokenized_count: 0 },
  { role: 'assistant', content: 'Hello *****, nice to meet you.', pii_detected: [] },
  { role: 'user', content: 'mail ali@example.com', action_taken: 'TOKENIZE', was_blocked: false,
    pii_detected: [{ type: 'EMAIL', action: 'tokenize', start: 5, end: 20 }],
    blocked_types: [], masked_count: 0, tokenized_count: 1 },
  { role: 'assistant', content: 'Noted: ali@example.com', pii_detected: [] },
  { role: 'user', content: 'I am *****, mail ali@example.com', action_taken: 'TOKENIZE', was_blocked: false,
    pii_detected: [{ type: 'FIRST_NAME', action: 'mask' }, { type: 'EMAIL', action: 'tokenize' }],
    blocked_types: [], masked_count: 1, tokenized_count: 1 },
  { role: 'assistant', content: 'Hi *****.', pii_detected: [] },
  { role: 'user', content: 'Hello I am *****', action_taken: 'BLOCK', was_blocked: true,
    pii_detected: [{ type: 'FIRST_NAME', action: 'mask' }],
    blocked_layer: 'L2', blocked_reason: 'Blocked by Layer 2 (Bedrock Guardrail) on the model reply: NAME',
    blocked_types: ['NAME'], masked_count: 0, tokenized_count: 0 },
  { role: 'assistant', content: 'Your request could not be processed', pii_detected: [] },
];

function rowsOf(thread) {
  return thread.children.map((row) => {
    const alert = row.find('alert')[0];
    if (alert) return 'alert:' + alert.className.replace('alert ', '');
    if (row.find('blocked-badge').length) return 'user:blocked';
    return row.className.replace('msg ', '');
  });
}

function renderStored(rows) {
  const { ctx, thread } = page();
  ctx.turnsFromStoredMessages(rows).forEach((t) => ctx.renderTurn(t));
  return thread;
}

test('each stored turn renders its badge or notice after a reload', () => {
  const thread = renderStored(STORED);
  assert.deepEqual(rowsOf(thread), [
    'user:blocked', 'alert:alert-block',                         // blocked (L1)
    'user', 'assistant', 'alert:alert-notice',                   // masked
    'user', 'assistant', 'alert:alert-info',                     // tokenized
    'user', 'assistant', 'alert:alert-info', 'alert:alert-notice', // mixed
    'user:blocked', 'alert:alert-block',                         // blocked (L2)
  ]);
  const blocks = thread.find('alert-block');
  assert.match(blocks[0].textContent, /Blocked by Layer 1 \(policy BLOCK on TC_KIMLIK\)/);
  assert.match(blocks[0].textContent, /not sent to the model/);
  assert.match(blocks[1].textContent, /Blocked by Layer 2 \(Bedrock Guardrail\) on the model reply: NAME/);
  assert.match(blocks[1].textContent, /already masked or tokenized/);
  assert.doesNotMatch(blocks[1].textContent, /not sent to the model/);
  // The stored block notice is not drawn as an assistant bubble (the live turn has none).
  assert.ok(!thread.textContent.includes('could not be processed'));
});

test('a stored turn renders exactly like the live turn', () => {
  const live = page();
  const response = { processed_input: 'Hello I am *****', response: 'Hello *****, nice to meet you.',
    was_blocked: false, pii_detected: [{ type: 'FIRST_NAME', action: 'mask' }],
    masked_count: 1, tokenized_count: 0 };
  live.ctx.renderTurn(live.ctx.turnFromChatResponse(response, 'Hello I am Orkun'));
  const stored = renderStored(STORED.slice(2, 4));
  assert.deepEqual(rowsOf(live.thread), rowsOf(stored));
  assert.equal(live.thread.textContent, stored.textContent);

  const blockedLive = page();
  blockedLive.ctx.renderTurn(blockedLive.ctx.turnFromChatResponse({
    processed_input: 'Hello I am *****', response: 'Your request could not be processed',
    was_blocked: true, pii_detected: [{ type: 'FIRST_NAME', action: 'mask' }],
    blocked_types: ['NAME'], blocked_layer: 'L2',
    blocked_reason: 'Blocked by Layer 2 (Bedrock Guardrail) on the model reply: NAME' }, 'x'));
  assert.equal(blockedLive.thread.textContent, renderStored(STORED.slice(8)).textContent);
});

test('old rows without the new fields still render from action_taken', () => {
  const old = [
    { role: 'user', content: 'my id is 10000000146', action_taken: 'BLOCK',
      pii_detected: [{ type: 'TC_KIMLIK', action: 'block' }, { type: 'FIRST_NAME', action: 'mask' }] },
    { role: 'assistant', content: 'Your request could not be processed' },
    { role: 'user', content: 'Hello I am *****', action_taken: 'MASK',
      pii_detected: [{ type: 'FIRST_NAME', action: 'mask' }] },
    { role: 'assistant', content: 'Hello *****.' },
  ];
  const thread = renderStored(old);
  assert.deepEqual(rowsOf(thread),
    ['user:blocked', 'alert:alert-block', 'user', 'assistant', 'alert:alert-notice']);
  const warning = thread.find('alert-block')[0].textContent;
  // Only the type whose action was "block" is named, not the masked name.
  assert.match(warning, /contains PII \(TC_KIMLIK\)/);
  assert.doesNotMatch(warning, /FIRST_NAME/);
});

test('an old later-layer block (masked entities only) is not blamed on Layer 1', () => {
  const thread = renderStored([
    { role: 'user', content: 'Hello I am *****', action_taken: 'BLOCK',
      pii_detected: [{ type: 'FIRST_NAME', action: 'mask' }] },
    { role: 'assistant', content: 'Your request could not be processed' },
  ]);
  const warning = thread.find('alert-block')[0].textContent;
  assert.match(warning, /a later layer/);
  assert.doesNotMatch(warning, /not sent to the model/);
});

test('a reply without its user row and a user row without a reply both render', () => {
  const thread = renderStored([
    { role: 'assistant', content: 'orphan' },
    { role: 'user', content: 'q', action_taken: 'ALLOW', pii_detected: [] },
  ]);
  assert.deepEqual(rowsOf(thread), ['assistant', 'user']);
});

test('loadMessages and postChatTurn both go through renderTurn', () => {
  const load = extractFunction(script, 'loadMessages');
  const post = extractFunction(script, 'postChatTurn');
  assert.match(load, /turnsFromStoredMessages\(msgs\)\.forEach\(function \(t\) \{ renderTurn\(t\); \}\)/);
  assert.match(post, /renderTurn\(turnFromChatResponse\(data, text\)/);
  for (const fn of [load, post]) {
    assert.doesNotMatch(fn, /showBlockedWarning|showMaskNotice|showTokenizeNotice|appendUserMessage/);
  }
});


test('restored tokens in an answer get their own note, live and after a reload', () => {
  const live = page();
  live.ctx.renderTurn(live.ctx.turnFromChatResponse({
    processed_input: 'what is the patient name', response: 'The patient is Ayse Kaya.',
    was_blocked: false, pii_detected: [], masked_count: 0, tokenized_count: 0,
    restored_count: 1, restored_types: { NAME: 1 } }, 'what is the patient name'));
  assert.deepEqual(rowsOf(live.thread), ['user', 'assistant', 'alert:alert-info alert-restored']);
  const note = live.thread.find('alert-restored')[0].textContent;
  assert.match(note, /1 value in this answer restored from your session's token store/);
  assert.match(note, /NAME/);
  assert.ok(!note.includes('Ayse'));
  const stored = renderStored([
    { role: 'user', content: 'what is the patient name', action_taken: 'ALLOW', pii_detected: [],
      masked_count: 0, tokenized_count: 0 },
    { role: 'assistant', content: 'The patient is Ayse Kaya.', restored_count: 1,
      restored_types: { NAME: 1 } },
  ]);
  assert.equal(stored.textContent, live.thread.textContent);
});

test('no restored note when nothing was restored or the turn was blocked', () => {
  const t = page();
  t.ctx.renderTurn(t.ctx.turnFromChatResponse({ processed_input: 'hi', response: 'Hello.',
    was_blocked: false, pii_detected: [], restored_count: 0, restored_types: {} }, 'hi'));
  t.ctx.renderTurn(t.ctx.turnFromChatResponse({ processed_input: 'x', response: 'blocked',
    was_blocked: true, pii_detected: [], blocked_layer: 'L2', restored_count: 2 }, 'x'));
  assert.equal(t.thread.find('alert-restored').length, 0);
});

test('a question sent with a document shows only the question in the user bubble', () => {
  const t = page();
  const sep = t.ctx.documentSeparator();
  t.ctx.renderTurn(t.ctx.turnFromChatResponse({
    processed_input: 'what is the patient name' + sep + 'Name: PATIENT TEST ... long report',
    response: 'PATIENT TEST.', was_blocked: false, pii_detected: [] }, 'x'));
  const user = t.thread.children[0].textContent;
  assert.equal(user.includes('what is the patient name'), true);
  assert.equal(user.includes('long report'), false);
  assert.equal(t.ctx.userPart('plain question'), 'plain question');
});


test('a picture token in an answer is shown as the redacted picture, live and after a reload', async () => {
  const URL0 = '/sessions/8f1c2e4a-1111-4222-8333-944455556666/pictures/ab12cd34ef56ab12';
  const live = page();
  live.ctx.renderTurn(live.ctx.turnFromChatResponse({
    processed_input: 'what is in the picture?', response: 'It shows [[image:0]] with the face blurred.',
    was_blocked: false, pii_detected: [], images: [{ key: 0, url: URL0 }] }, 'x'));
  await new Promise((r) => setTimeout(r, 0));
  const imgs = live.thread.all().filter((n) => n.tag === 'img');
  assert.equal(imgs.length, 1);
  // Fetched from the rebuilt same-origin address; shown from a local blob URL.
  assert.deepEqual(live.ctx.fetches, [URL0]);
  assert.equal(imgs[0].src, 'blob:local-1');
  assert.match(live.thread.textContent, /It shows  with the face blurred\./);
  const stored = renderStored([
    { role: 'user', content: 'what is in the picture?', action_taken: 'ALLOW', pii_detected: [] },
    { role: 'assistant', content: 'It shows [[image:0]] with the face blurred.',
      images: [{ key: 0, url: URL0 }] },
  ]);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(stored.all().filter((n) => n.tag === 'img').length, 1);
});

test('a picture that does not load stays the text [picture]', async () => {
  const t = page();
  t.ctx.fetch = async () => ({ ok: false });
  t.ctx.renderTurn(t.ctx.turnFromChatResponse({ processed_input: 'q', response: 'See [[image:0]].',
    was_blocked: false, pii_detected: [],
    images: [{ key: 0, url: '/sessions/8f1c2e4a-1111-4222-8333-944455556666/pictures/ab12cd34ef56ab12' }] }, 'q'));
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(t.thread.all().filter((n) => n.tag === 'img').length, 0);
  assert.match(t.thread.textContent, /See \[picture\]\./);
});

test('a picture marker without a valid same-origin URL stays text', () => {
  const t = page();
  t.ctx.renderTurn(t.ctx.turnFromChatResponse({ processed_input: 'q', response: 'See [[image:0]].',
    was_blocked: false, pii_detected: [], images: [{ key: 0, url: 'https://evil.example/x.png' }] }, 'q'));
  assert.equal(t.thread.all().filter((n) => n.tag === 'img').length, 0);
  assert.match(t.thread.textContent, /See \[picture\]\./);
});
