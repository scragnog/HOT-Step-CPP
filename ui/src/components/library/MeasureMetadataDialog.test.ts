import assert from 'node:assert/strict';
import test from 'node:test';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { parseHTML } from 'linkedom';

const { window, document } = parseHTML('<html><body><div id="root"></div></body></html>');
Object.assign(window, { location: new URL('http://localhost:3000/'), innerHeight: 800 });
Object.assign(window.HTMLElement.prototype, {
  getBoundingClientRect: () => ({ top: 10, bottom: 40, left: 10, width: 160 }),
  scrollIntoView: () => {},
});
Object.assign(globalThis, { window, document, IS_REACT_ACT_ENVIRONMENT: true });
const { MeasureMetadataDialog } = await import('./MeasureMetadataDialog');
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

async function scenario(
  run: (ctx: {
    click: (label: string) => Promise<void>;
    calls: { url: string; method: string; body: unknown }[];
    song: { id: string; title: string; audio_url: string; bpm: number; key_scale: string };
    fail: () => void;
    queue: (ahead: number | null) => void;
    reopen: () => Promise<void>;
    waitForResult: () => Promise<void>;
    closed: () => number;
  }) => Promise<void>,
) {
  const originalFetch = globalThis.fetch;
  const calls: { url: string; method: string; body: unknown }[] = [];
  const song = {
    id: 'track',
    title: 'Test track',
    audio_url: '/audio/track.wav',
    bpm: 80,
    key_scale: 'D Minor',
  };
  let fail = false;
  let closed = 0;
  let ahead: number | null = null;
  globalThis.fetch = (async (url: string, init?: RequestInit) => {
    const method = init?.method || 'GET';
    calls.push({
      url: String(url),
      method,
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    });
    if (String(url).endsWith('/analyze/jobs')) return json({ id: 'job' }, 202);
    if (String(url).endsWith('/analyze/jobs/job')) {
      if (ahead !== null) return json({ status: 'queued', ahead });
      if (fail)
        return json({
          status: 'failed',
          error: 'Essentia is not installed. No metadata was saved.',
        });
      return json({
        status: 'done',
        result: {
          bpm: 123,
          key: 'G',
          scale: 'major',
          bpmBackend: 'essentia',
          keyBackend: 'sheetsage2',
        },
      });
    }
    return json({ song });
  }) as typeof fetch;
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: 0 }, mutations: { retry: false } },
  });
  const root = createRoot(document.getElementById('root')!);
  const settle = () => new Promise((resolve) => setTimeout(resolve, 30));
  const render = (open: boolean) =>
    root.render(
      createElement(
        QueryClientProvider,
        { client },
        open
          ? createElement(MeasureMetadataDialog, {
              songId: song.id,
              onClose: () => {
                closed++;
                render(false);
              },
            })
          : null,
      ),
    );
  const reopen = async () => {
    await act(async () => {
      render(true);
      await settle();
    });
    await act(settle);
  };
  try {
    await reopen();
    const click = async (label: string) => {
      const button = Array.from(document.querySelectorAll('button')).find(
        (b) => b.textContent === label,
      );
      assert.ok(button, `button ${label} exists`);
      assert.equal(button.hasAttribute('disabled'), false);
      await act(async () => {
        button.click();
        await settle();
      });
      await act(settle);
    };
    await run({
      click,
      calls,
      song,
      fail: () => {
        fail = true;
      },
      closed: () => closed,
      reopen,
      queue: (value) => {
        ahead = value;
      },
      waitForResult: async () => {
        await act(async () => {
          const deadline = Date.now() + 2500;
          while (client.isFetching() && Date.now() < deadline) await settle();
          assert.equal(client.isFetching(), 0, 'background request completed');
        });
      },
    });
  } finally {
    await act(async () => root.unmount());
    client.clear();
    globalThis.fetch = originalFetch;
  }
}

test('only confirmation writes BPM and key, leaving unrelated metadata alone', async () => {
  await scenario(async ({ click, calls, closed }) => {
    assert.equal(
      calls.some((c) => c.url.endsWith('/analyze/jobs')),
      false,
      'opening is not analysis',
    );
    await click('Measure BPM and key');
    assert.deepEqual(calls.find((c) => c.url.endsWith('/analyze/jobs'))?.body, {
      audioUrl: '/audio/track.wav',
      bpmBackend: 'beat-this',
      keyBackend: 'sheetsage2',
      device: 'auto',
    });
    assert.ok(document.body.textContent?.includes('80'));
    assert.ok(document.body.textContent?.includes('123'));
    const resultRows = Array.from(document.querySelectorAll('tbody tr'));
    assert.match(resultRows[0].textContent || '', /Essentia/);
    assert.match(resultRows[1].textContent || '', /SheetSage2/);
    assert.ok(document.body.textContent?.includes('D Minor'));
    assert.ok(document.body.textContent?.includes('G Major'));
    assert.equal(
      calls.some((c) => c.method === 'PATCH'),
      false,
    );
    await click('Replace saved values');
    assert.deepEqual(
      calls.filter((c) => c.method === 'PATCH').map((c) => c.body),
      [{ bpm: 123, key_scale: 'G Major' }],
    );
    assert.equal(closed(), 1);
  });
});

test('choosing CPU or GPU sends it with the selected detectors', async () => {
  for (const device of ['CPU', 'GPU']) {
    await scenario(async ({ click, calls }) => {
      const trigger = document.querySelector<HTMLButtonElement>(
        '[role="combobox"][aria-label="Detector device"]',
      );
      assert.ok(trigger);
      assert.equal(trigger.textContent, 'Auto');
      await act(async () => {
        trigger.click();
      });
      await click(device);
      assert.equal(trigger.textContent, device);
      await click('Measure BPM and key');
      assert.deepEqual(calls.find((c) => c.url.endsWith('/analyze/jobs'))?.body, {
        audioUrl: '/audio/track.wav',
        bpmBackend: 'beat-this',
        keyBackend: 'sheetsage2',
        device: device.toLowerCase(),
      });
    });
  }
});

test('cancel and missing Essentia never save', async () => {
  await scenario(async ({ click, calls }) => {
    await click('Measure BPM and key');
    await click('Cancel');
    assert.equal(
      calls.some((c) => c.method === 'PATCH'),
      false,
    );
  });
  await scenario(async ({ click, calls, fail }) => {
    fail();
    await click('Measure BPM and key');
    assert.match(
      document.querySelector('[role="alert"]')?.textContent || '',
      /Essentia is not installed/,
    );
    assert.equal(
      calls.some((c) => c.method === 'PATCH'),
      false,
    );
    assert.equal(
      Array.from(document.querySelectorAll('button')).some(
        (b) => b.textContent === 'Replace saved values',
      ),
      false,
    );
  });
});

test('a manual edit made after measuring is preserved', async () => {
  await scenario(async ({ click, calls, song }) => {
    await click('Measure BPM and key');
    song.bpm = 90;
    await click('Replace saved values');
    assert.match(
      document.querySelector('[role="alert"]')?.textContent || '',
      /changed during measurement/,
    );
    assert.equal(
      calls.some((c) => c.method === 'PATCH'),
      false,
    );
  });
});

test('a queued measurement can finish after closing and be reviewed on reopening', async () => {
  await scenario(async ({ click, queue, calls, closed, reopen, waitForResult }) => {
    queue(2);
    await click('Measure BPM and key');
    assert.match(
      document.querySelector('[role="status"]')?.textContent || '',
      /GPU queue \(position 3\)/,
    );
    await click('Continue in background');
    assert.equal(closed(), 1);
    assert.equal(document.querySelector('[role="dialog"]'), null);
    queue(null);
    await waitForResult();
    assert.equal(
      calls.some((c) => c.method === 'PATCH'),
      false,
    );
    await reopen();
    assert.match(document.querySelector('tbody')?.textContent || '', /123/);
    await click('Replace saved values');
    assert.deepEqual(
      calls.filter((c) => c.method === 'PATCH').map((c) => c.body),
      [{ bpm: 123, key_scale: 'G Major' }],
    );
    assert.equal(
      calls.filter((c) => c.url.endsWith('/analyze/jobs') && c.method === 'POST').length,
      1,
    );
  });
});
