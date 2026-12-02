// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0
//
// An upload always goes into a server-side session, and a session the server no longer
// has ("Session not found") is replaced by a new one and the file sent once more.
//
// Run:  node --test tests/js/*.test.mjs
// The chat page's own functions are extracted from chat_ui.html and run in a vm.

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

function harness(responses, sessionId) {
  const sent = [];
  const notes = [];
  let created = 0;
  const ctx = {
    API_BASE: '', currentSessionId: sessionId, sessionsCache: [],
    FormData: class { constructor() { this.parts = {}; } append(k, v) { this.parts[k] = v; } },
    fetch: async (url, opts) => {
      sent.push({ url, session: opts.body.parts.session_id });
      const r = responses.shift();
      return { status: r.status, ok: r.status < 300,
               clone() { return { text: async () => r.body || '' }; } };
    },
    createSession: async () => ({ id: 'new-' + (++created) }),
    setHashSession() {}, renderSessionList() {},
    appendSystem: (t) => notes.push(t),
  };
  vm.createContext(ctx);
  vm.runInContext(['ensureSession', 'postUpload'].map((n) => 'async ' + extractFunction(script, n))
    .join('\n').replace(/async async /g, 'async '), ctx);
  return { ctx, sent, notes };
}

test('an upload without a session first creates one and sends its id', async () => {
  const h = harness([{ status: 202 }], null);
  const out = await h.ctx.postUpload({ name: 'a.pdf' });
  assert.equal(out.res.status, 202);
  assert.deepEqual(h.sent.map((s) => s.session), ['new-1']);
});

test('a session the server no longer has is replaced and the file sent once more', async () => {
  const h = harness([{ status: 404, body: '{"detail":"Session not found."}' }, { status: 202 }], 'gone');
  const out = await h.ctx.postUpload({ name: 'image.png' });
  assert.equal(out.res.status, 202);
  assert.deepEqual(h.sent.map((s) => s.session), ['gone', 'new-1']);
  assert.equal(h.notes.length, 1);
});

test('a second 404 is returned, not retried forever', async () => {
  const h = harness([{ status: 404, body: '{"detail":"Session not found."}' },
                     { status: 404, body: '{"detail":"Session not found."}' }], 'gone');
  const out = await h.ctx.postUpload({ name: 'image.png' });
  assert.equal(out.res.status, 404);
  assert.equal(h.sent.length, 2);
});
