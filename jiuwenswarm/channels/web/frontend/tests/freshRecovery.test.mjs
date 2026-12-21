import assert from 'node:assert/strict';
import test from 'node:test';
import { JSDOM } from 'jsdom';

const dom = new JSDOM('<div id="app"></div>', { url: 'http://localhost/' });
globalThis.window = dom.window;
globalThis.document = dom.window.document;
globalThis.IS_REACT_ACT_ENVIRONMENT = true;

const { act, createElement } = await import('react');
const { createRoot } = await import('react-dom/client');
const { FreshRecoveryControl } = await import('../node_modules/.cache/fresh-recovery.mjs');

const campaign = {
  campaign_id: 'crun-123456789abc',
  status: 'paused',
  current_iteration: 1,
  factory_pause: { schema: 'factory.fresh-pause/1', task_id: 'task-one', pause_id: 'pause-one' },
};
const preview = {
  campaign_id: campaign.campaign_id,
  task_id: campaign.factory_pause.task_id,
  pause_id: campaign.factory_pause.pause_id,
  iteration: 1,
  wave_id: 'gui-wave-crun-123456789abc-iter1',
  attempt_id: 'attempt-1',
  checkpoint: 'a'.repeat(64),
};

async function render(t, response, row = campaign) {
  const requests = [];
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/factory/cockpit/campaign-recovery');
    assert.equal(options.method, 'POST');
    assert.equal(options.headers['Content-Type'], 'application/json');
    const data = JSON.parse(options.body);
    requests.push(data);
    return response(data);
  });
  const root = createRoot(document.getElementById('app'));
  t.after(() => act(() => root.unmount()));
  await act(async () => root.render(createElement(FreshRecoveryControl, { campaign: row, disabled: false })));
  return requests;
}

function button(name) {
  return document.querySelector(`[data-testid="factory-runs-recovery-${name}"]`);
}

test('review and cancel do not release anything, confirmation returns the exact checkpoint once', async (t) => {
  const calls = await render(t, ({ action }) =>
    Response.json(action === 'preview' ? preview : { release_id: 'release-one' }),
  );
  assert.equal(calls.length, 0);
  assert.equal(button('confirm'), null);
  await act(async () => button('preview').click());
  assert.ok(document.body.textContent.includes(preview.checkpoint));
  await act(async () => button('cancel').click());
  assert.deepEqual(calls, [{ action: 'preview', campaign_id: campaign.campaign_id }]);
  await act(async () => button('preview').click());
  await act(async () => button('confirm').click());
  assert.deepEqual(calls.slice(1), [calls[0], { action: 'resume', confirmation: preview }]);
  assert.match(document.body.textContent, /release-one/);
  assert.equal(button('confirm'), null);
});

test('a preview for a different native task cannot be confirmed', async (t) => {
  await render(t, () => Response.json({ ...preview, task_id: 'other' }));
  await act(async () => button('preview').click());
  assert.equal(button('confirm'), null);
  assert.ok(document.querySelector('[role="alert"]'));
});

test('a stale confirmation is discarded after conflict', async (t) => {
  await render(t, ({ action }) =>
    action === 'preview' ? Response.json(preview) : new Response(null, { status: 409 }),
  );
  await act(async () => button('preview').click());
  await act(async () => button('confirm').click());
  assert.equal(button('confirm'), null);
  assert.ok(button('preview'));
});

const protectedCampaign = { ...campaign, recovery_receipt: { receipt_id: 'first', release_id: 'release-one' } };
const followUp = {
  ...preview,
  previous_receipt_id: 'first',
  previous_release_id: 'release-one',
  node_id: 'inspect_engine',
  dispatch_digest: 'b'.repeat(64),
  correction_sha256: 'c'.repeat(64),
  prepared_sha256: 'd'.repeat(64),
};

test('a protected pause requires a distinct preview and returns the server proof unchanged', async (t) => {
  const calls = await render(
    t,
    ({ action }) => Response.json(action === 'preview_follow_up' ? followUp : { release_id: 'release-two' }),
    protectedCampaign,
  );
  assert.equal(calls.length, 0);
  assert.match(document.body.textContent, /release-one/);
  assert.equal(button('confirm'), null);
  await act(async () => button('preview').click());
  assert.ok(document.body.textContent.includes(followUp.dispatch_digest));
  await act(async () => button('confirm').click());
  assert.deepEqual(calls, [
    { action: 'preview_follow_up', campaign_id: campaign.campaign_id },
    { action: 'resume_follow_up', confirmation: followUp },
  ]);
  assert.match(document.body.textContent, /release-two/);
  assert.equal(button('confirm'), null);
});

test('a foreign earlier release or missing correction cannot be confirmed', async (t) => {
  const responses = [
    { ...followUp, previous_release_id: 'other' },
    { ...followUp, correction_sha256: '' },
  ];
  await render(t, () => Response.json(responses.shift()), protectedCampaign);
  for (let i = 0; i < 2; i++) {
    await act(async () => button('preview').click());
    assert.equal(button('confirm'), null);
    assert.ok(document.querySelector('[role="alert"]'));
  }
});

test('after the follow-up the campaign cannot be released again', async (t) => {
  const calls = await render(t, () => assert.fail(), {
    ...protectedCampaign,
    follow_up_receipt: { release_id: 'release-two' },
  });
  assert.equal(calls.length, 0);
  assert.match(document.body.textContent, /release-two/);
  assert.equal(document.querySelector('button'), null);
});
