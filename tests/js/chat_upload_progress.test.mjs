// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0
//
// The upload progress bar in the "Processing document" bubble (renderUploadProgress):
// the percentage and the stage name while the job runs, hidden once it is complete.
//
// Run:  node --test tests/js/*.test.mjs
//
// The page's own functions are extracted from the inline <script> of
// backend/orchestrator/chat_ui.html and run in a vm context against a small DOM stub.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const html = readFileSync(path.join(here, '..', '..', 'backend', 'orchestrator', 'chat_ui.html'), 'utf8');
const script = [...html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script\s*>/gi)]
  .map((m) => m[1]).sort((a, b) => b.length - a.length)[0];

function extract(src, start) {
  const at = src.indexOf(start);
  assert.ok(at >= 0, 'chat_ui.html has no ' + start);
  let depth = 0;
  for (let i = src.indexOf('{', at); i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}' && --depth === 0) return src.slice(at, i + 1) + (start.startsWith('const') ? ';' : '');
  }
  throw new Error('unbalanced ' + start);
}

class Node {
  constructor(tag) {
    this.tag = tag; this.className = ''; this.children = []; this._text = '';
    this.hidden = false; this.style = {}; this.attrs = {}; this.htmlWrites = 0;
  }
  appendChild(c) { this.children.push(c); c.parent = this; return c; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  set innerHTML(v) { this.htmlWrites++; }
  all() { return [this, ...this.children.flatMap((c) => c.all())]; }
  find(cls) { return this.all().filter((n) => (' ' + n.className + ' ').includes(' ' + cls + ' ')); }
  querySelector(sel) { return this.find(sel.slice(1))[0] || null; }
}

function setup() {
  const ctx = { document: { createElement: (t) => new Node(t) } };
  vm.createContext(ctx);
  vm.runInContext([
    extract(script, 'const UPLOAD_STAGE_LABELS = {'),
    extract(script, 'function renderUploadProgress('),
    'this.UPLOAD_STAGE_LABELS = UPLOAD_STAGE_LABELS;',
  ].join('\n'), ctx);
  const row = new Node('div');
  row.className = 'msg system';
  const bubble = row.appendChild(new Node('div'));
  bubble.className = 'bubble';
  bubble.textContent = 'Processing document…';
  return { ctx, row, bubble };
}

test('a running job shows the bar with its percentage and stage name', () => {
  const { ctx, row, bubble } = setup();
  ctx.renderUploadProgress(row, { status: 'processing', stage: 'pictures', progress: 42 });
  const [wrap] = row.find('upload-progress');
  assert.ok(wrap, 'the bar is created');
  assert.equal(wrap.parent, bubble, 'inside the existing bubble');
  assert.equal(wrap.hidden, false);
  assert.equal(row.find('upload-progress-fill')[0].style.width, '42%');
  assert.equal(row.find('upload-progress-label')[0].textContent, '42% · Checking pictures');
  assert.equal(row.find('upload-progress-track')[0].attrs['aria-valuenow'], '42');
  assert.equal(row.all().reduce((n, x) => n + x.htmlWrites, 0), 0, 'no innerHTML');
});

test('every stage has a label and the bar is updated in place', () => {
  const { ctx, row } = setup();
  const stages = ['reading', 'text', 'pictures', 'checks', 'publishing'];
  assert.deepEqual([...Object.keys(ctx.UPLOAD_STAGE_LABELS)], stages);
  stages.forEach((stage, i) => {
    ctx.renderUploadProgress(row, { status: 'processing', stage, progress: i * 20 });
    assert.equal(row.find('upload-progress-label')[0].textContent,
      (i * 20) + '% · ' + ctx.UPLOAD_STAGE_LABELS[stage]);
  });
  assert.equal(row.find('upload-progress').length, 1, 'one bar for the whole job');
});

test('the shown percentage never goes down and stays within 0-100', () => {
  const { ctx, row } = setup();
  ctx.renderUploadProgress(row, { status: 'processing', stage: 'checks', progress: 80 });
  ctx.renderUploadProgress(row, { status: 'processing', stage: 'checks', progress: 60 });
  assert.equal(row.find('upload-progress-fill')[0].style.width, '80%');
  ctx.renderUploadProgress(row, { status: 'processing', stage: 'checks', progress: 250 });
  assert.equal(row.find('upload-progress-fill')[0].style.width, '100%');
  const fresh = setup();
  fresh.ctx.renderUploadProgress(fresh.row, { status: 'processing', progress: 'n/a' });
  assert.equal(fresh.row.find('upload-progress-label')[0].textContent, '0%');
});

test('an unknown stage shows the percentage only', () => {
  const { ctx, row } = setup();
  ctx.renderUploadProgress(row, { status: 'processing', stage: '<b>x</b>', progress: 10 });
  assert.equal(row.find('upload-progress-label')[0].textContent, '10%');
});

test('the bar is hidden when the job is complete', () => {
  const { ctx, row } = setup();
  ctx.renderUploadProgress(row, { status: 'processing', stage: 'publishing', progress: 95 });
  ctx.renderUploadProgress(row, { status: 'complete', stage: 'publishing', progress: 100 });
  assert.equal(row.find('upload-progress')[0].hidden, true);
});

test('the poll loop hands every status read to the progress bar', () => {
  assert.match(script, /if \(onStatus && data\) onStatus\(data\);/);
  assert.match(script, /pollUpload\(job\.job_id, function \(data\) \{ renderUploadProgress\(processing, data\); \}\)/);
});
