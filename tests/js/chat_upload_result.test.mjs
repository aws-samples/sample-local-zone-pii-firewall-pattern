// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0
//
// The upload result card text (uploadResultText): a title, one line per action Layer 1
// took (de-identified, masked, blocked, blurred, blacked out, left as is, checked
// clean) and a closing sentence that matches what happened.
//
// Run:  node --test tests/js/*.test.mjs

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
    else if (src[i] === '}' && --depth === 0) return src.slice(at, i + 1);
  }
  throw new Error('unbalanced ' + start);
}

const ctx = {};
vm.createContext(ctx);
vm.runInContext(extract(script, 'function uploadResultText(') + '\n' + extract(script, 'function uploadResultChips(')
  + '\nthis.uploadResultText = uploadResultText; this.uploadResultChips = uploadResultChips;', ctx);
const card = (actions) => ctx.uploadResultText('doc.pdf', { actions });
const zero = { pseudonymize: 0, mask: 0, block: 0, ignore: 0 };
const noPics = { blur: 0, box: 0, ignore: 0 };

test('each action gets its own line and the title counts what was protected', () => {
  const t = card({ text: { pseudonymize: 3, mask: 1, block: 2, ignore: 1 },
                   pictures: { blur: 1, box: 1, ignore: 0 }, pictures_clean: 2 });
  assert.match(t.title, /8 items of personal data protected/);
  assert.deepEqual([...t.lines], [
    '3 values de-identified with reversible tokens (shown to you again in answers)',
    '1 value masked (one-way, cannot be restored)',
    '2 values blocked (removed from the text for good)',
    '1 picture blurred',
    '1 picture blacked out',
    '1 value left as is, their type is set to ignore',
    '2 pictures checked: no personal data',
  ]);
  assert.match(t.body, /Only the redacted document and its tokenized text go on/);
});

test('a clean document says nothing was redacted and lists the checked pictures', () => {
  const t = card({ text: zero, pictures: noPics, pictures_clean: 1 });
  assert.match(t.title, /no PII detected/);
  assert.deepEqual([...t.lines], ['1 picture checked: no personal data']);
  assert.match(t.body, /No personal data was found, so nothing was redacted or tokenized\./);
  assert.doesNotMatch(t.title + t.body, /burned|protected|de-identified/);
});

test('values left as is by an ignore policy are named with their types', () => {
  const t = card({ text: { ...zero, ignore: 6 }, pictures: noPics, pictures_clean: 1,
                   text_types: { ignore: { ORGANIZATION: 6 } }, picture_types: {} });
  assert.match(t.title, /nothing redacted$/);
  assert.deepEqual([...t.lines], ['6 values left as is, their type is set to ignore: ORGANIZATION ×6',
                                  '1 picture checked: no personal data']);
  assert.doesNotMatch(t.title + t.body, /personal data found|protected/);
});

test('a picture with personal data left visible by policy says so in the title', () => {
  const t = card({ text: zero, pictures: { ...noPics, ignore: 1 }, pictures_clean: 0,
                   text_types: {}, picture_types: { ignore: { FACE: 1 } } });
  assert.match(t.title, /personal data left visible by policy/);
  assert.deepEqual([...t.lines], ['1 picture with personal data left visible, their type is set to ignore: FACE']);
});

test('the lines name the types of each action', () => {
  const t = card({ text: { pseudonymize: 3, mask: 0, block: 1, ignore: 0 }, pictures: { blur: 1, box: 0, ignore: 0 },
                   pictures_clean: 0, text_types: { pseudonymize: { NAME: 2, EMAIL: 1 }, block: { TC_KIMLIK: 1 } },
                   picture_types: { blur: { FACE: 1 } } });
  assert.deepEqual([...t.lines], [
    '3 values de-identified with reversible tokens (shown to you again in answers): EMAIL, NAME ×2',
    '1 value blocked (removed from the text for good): TC_KIMLIK',
    '1 picture blurred: FACE',
  ]);
});

test('the chips show only the types Layer 1 acted on, counted like the lines', () => {
  const data = { pii_summary: { ORGANIZATION: 4, NAME: 2 },
                 actions: { text: { pseudonymize: 3, mask: 0, block: 0, ignore: 6 }, pictures: { blur: 1, box: 0, ignore: 0 },
                            text_types: { pseudonymize: { NAME: 3 }, ignore: { ORGANIZATION: 6 } },
                            picture_types: { blur: { FACE: 1 } } } };
  assert.deepEqual({ ...ctx.uploadResultChips(data) }, { NAME: 3, FACE: 1 });
  assert.deepEqual({ ...ctx.uploadResultChips({ pii_summary: { NAME: 2 } }) }, { NAME: 2 });
  assert.deepEqual({ ...ctx.uploadResultChips({ pii_summary: { ORGANIZATION: 4 },
    actions: { text: { ignore: 6 }, text_types: { ignore: { ORGANIZATION: 6 } }, picture_types: {} } }) }, {});
});

test('an older job without action counts falls back to the type counts', () => {
  assert.match(ctx.uploadResultText('a.pdf', { pii_summary: { NAME: 2 } }).title, /2 PII items found/);
  assert.match(ctx.uploadResultText('a.pdf', { pii_summary: {} }).title, /no PII detected/);
});
