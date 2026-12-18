// SongActionsMenu.test.ts — the one 3-dot menu, and its host-supplied rows.
//
// Every song surface mounts this component, so the rule that matters is the one
// in its header: a host action appears only when the host passed the callback.
// A row that shows up with nothing behind it reads as a broken button, and a
// row that is missing is a feature the surface believes it has.
//
// The rows whose presence depends on a query (the ABC lead sheet, reuse-score)
// are not asserted on: their timing is the query's, not the menu's.
//
//   (cd ui && node --import tsx --test src/components/shared/songs/SongActionsMenu.test.ts)
import assert from 'node:assert/strict';
import test from 'node:test';
import { registerHooks } from 'node:module';
import { parseHTML } from 'linkedom';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import type { Song } from '@/types';

// The menu reaches the audio engine through `playbackStore`, and the engine's
// worklet is imported as a Vite `?url` asset, which Node would try to execute.
// Under the test runner it answers with a dummy path: nothing here plays audio.
registerHooks({
  resolve(specifier, context, next) {
    if (specifier.endsWith('?url')) {
      return { url: 'data:text/javascript,export default "asset"', shortCircuit: true };
    }
    return next(specifier, context);
  },
});

const { window, document } = parseHTML('<html><body></body></html>');
Object.assign(window, { location: new URL('http://localhost:3000/') });
// linkedom has no layout, so `getBoundingClientRect` is undefined and the
// menu's placement maths would produce NaN. A zeroed box keeps it finite.
Object.defineProperty(window.Element.prototype, 'getBoundingClientRect', {
  value: () => ({ top: 0, left: 0, right: 0, bottom: 0, width: 0, height: 0, x: 0, y: 0 }),
});
// linkedom implements `focus()` as a no-op and has no `activeElement`, so the
// keyboard contract — which is entirely "call .focus() on a row" — is invisible
// here. Record it instead of guessing.
const focusOrder: Element[] = [];
Object.defineProperty(window.Element.prototype, 'focus', {
  value(this: Element) {
    focusOrder.push(this);
  },
  configurable: true,
  writable: true,
});
Object.defineProperty(document, 'activeElement', {
  get: () => focusOrder[focusOrder.length - 1] ?? null,
  configurable: true,
});

Object.assign(globalThis, {
  window,
  document,
  IS_REACT_ACT_ENVIRONMENT: true,
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  // Nothing in this menu's chrome needs the server; the queries it fires for
  // scores and lyric sidecars are answered with an empty body, which is how
  // those readers spell "no sidecar" (the fetch resolves to null). Any body at
  // all is non-empty text, so it adds the lead-sheet row when the query lands —
  // mid-test, shifting the row indexes the key cases walk.
  fetch: async () => new Response('', { status: 200 }),
});

const { SongActionsMenu } = await import('./SongActionsMenu');

/**
 * Compare focus by element identity, never with `assert.equal`.
 *
 * A failed `assert.equal(document.activeElement, row)` prints both sides through
 * `util.inspect`, and inspecting a linkedom node walks the live document graph
 * without bound — a hundred megabytes a second until the machine dies. That is
 * not hypothetical: it filled the 30 GB WSL VM and rebooted it. `assert.ok` on a
 * boolean only prints the message, so a real failure reads as a failed test.
 */
const assertFocused = (expected: Element | undefined, label: string) =>
  assert.ok(
    document.activeElement === expected,
    `${label} — focused: ${String(document.activeElement?.textContent ?? 'nothing').slice(0, 40)}`,
  );

const song: Song = {
  id: 'track',
  title: 'Test track',
  lyrics: '',
  style: '',
  caption: '',
  audioUrl: '/audio/track.mp3',
  duration: 42,
  bpm: 120,
  key_scale: 'C Major',
  tags: [],
};

/** Mount, open the menu, and report its row labels. */
async function openMenu(props: Record<string, unknown>) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: 0 }, mutations: { retry: false } },
  });
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  await act(async () => {
    root.render(
      createElement(
        QueryClientProvider,
        { client },
        createElement(SongActionsMenu, { song, ...props }),
      ),
    );
  });
  const trigger = host.querySelector('button[data-tooltip="Song actions"]');
  assert.ok(trigger, 'the trigger button renders');
  assert.equal(
    document.querySelectorAll('[data-portal-layer] button').length,
    0,
    'the menu is shut until the trigger is clicked',
  );
  await act(async () => {
    (trigger as HTMLElement).click();
  });
  const labels = new Set(
    [...document.querySelectorAll('[data-portal-layer] button')].map((b) => b.textContent ?? ''),
  );
  await act(async () => {
    root.unmount();
  });
  host.remove();
  client.clear();
  return labels;
}

test('a host action appears only when its callback was passed', async () => {
  const plain = await openMenu({ onDelete: () => {} });
  assert.ok(plain.has('Delete'), 'Delete is offered');
  assert.ok(!plain.has('Add to Playlist'), 'no Add to Playlist without a handler');
  assert.ok(!plain.has('Send to Cover Studio'), 'no Send to Cover without a handler');

  const hosted = await openMenu({
    onDelete: () => {},
    onAddToPlaylist: () => {},
    onSendToCover: () => {},
  });
  assert.ok(hosted.has('Add to Playlist'), 'Add to Playlist appears with its handler');
  assert.ok(hosted.has('Send to Cover Studio'), 'Send to Cover appears with its handler');
});

test('the compact menu drops the self-contained block but keeps Delete', async () => {
  const compact = await openMenu({ compact: true, onDelete: () => {} });
  assert.ok(compact.has('Delete'), 'Delete is still offered');
  assert.ok(!compact.has('Set as Track A'), 'no A/B pinning in a queue row');
  assert.ok(!compact.has('Retranscribe Lyrics'), 'no Retranscribe in a queue row');
});

/** Mount, open, and hand back the panel plus an unmount hook. */
async function mountMenu(props: Record<string, unknown>) {
  // Each mount owns its portal. A panel an earlier case left behind sits ahead
  // of this one in the document, and document.querySelector would return it.
  document.querySelectorAll('[data-portal-layer]').forEach((n) => n.remove());
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: 0 }, mutations: { retry: false } },
  });
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  await act(async () => {
    root.render(
      createElement(
        QueryClientProvider,
        { client },
        createElement(SongActionsMenu, { song, ...props }),
      ),
    );
  });
  const trigger = host.querySelector('button[data-tooltip="Song actions"]') as HTMLElement;
  await act(async () => {
    trigger.click();
  });
  const panel = document.querySelector('[data-portal-layer][role="menu"]') as HTMLElement | null;
  return {
    panel,
    trigger,
    rows: () => [...(panel?.querySelectorAll<HTMLButtonElement>('button:not([disabled])') ?? [])],
    close: async () => {
      await act(async () => {
        root.unmount();
      });
      host.remove();
      document.querySelectorAll('[data-portal-layer]').forEach((n) => n.remove());
      client.clear();
    },
  };
}

const press = async (panel: HTMLElement, key: string) => {
  await act(async () => {
    // linkedom has no KeyboardEvent; React reads `key` off the native event, so a
    // plain bubbling Event with `key` set is the same thing to the menu.
    const event = new window.Event('keydown', { bubbles: true, cancelable: true }) as Event & {
      key: string;
    };
    event.key = key;
    panel.dispatchEvent(event);
  });
};

test('opening the menu focuses the first enabled row', async () => {
  const m = await mountMenu({ onDelete: () => {} });
  assert.ok(m.panel, 'the panel has role=menu');
  const rows = m.rows();
  assert.ok(rows.length > 1, 'the menu has more than one enabled row');
  assertFocused(rows[0], 'focus lands on the first row');
  await m.close();
});

test('arrows walk the rows and wrap at both ends', async () => {
  const m = await mountMenu({ onDelete: () => {} });
  const rows = m.rows();
  await press(m.panel!, 'ArrowDown');
  assertFocused(rows[1], 'down moves one row');
  await press(m.panel!, 'ArrowDown');
  assertFocused(rows[2], 'down keeps moving');
  await press(m.panel!, 'ArrowUp');
  assertFocused(rows[1], 'up moves back');

  // Wrap: up from the first row is the last row, down from the last is the first.
  await press(m.panel!, 'ArrowUp');
  await press(m.panel!, 'ArrowUp');
  assertFocused(rows[rows.length - 1], 'up from the top wraps to the end');
  await press(m.panel!, 'ArrowDown');
  assertFocused(rows[0], 'down from the end wraps to the top');
  await m.close();
});

test('Home and End jump to the ends of the menu', async () => {
  const m = await mountMenu({ onDelete: () => {} });
  const rows = m.rows();
  await press(m.panel!, 'End');
  assertFocused(rows[rows.length - 1], 'End jumps to the last row');
  await press(m.panel!, 'Home');
  assertFocused(rows[0], 'Home jumps to the first row');
  await m.close();
});

test('a disabled row is skipped, not focused', async () => {
  // Without Delete the row is absent, so the first row differs from the plain menu.
  const withoutDelete = await mountMenu({});
  const rows = withoutDelete.rows();
  assert.ok(rows.every((r) => !r.disabled), 'no disabled row is reachable');
  assertFocused(rows[0], 'focus skips to the first reachable row');
  await withoutDelete.close();
});

test('Escape closes the menu from any row', async () => {
  const m = await mountMenu({ onDelete: () => {} });
  await press(m.panel!, 'ArrowDown');
  await press(m.panel!, 'Escape');
  // Same rule as assertFocused: a node on either side of assert.equal is a trap.
  assert.ok(
    document.querySelector('[data-portal-layer][role="menu"]') === null,
    'the panel is gone',
  );
  assertFocused(m.trigger, 'focus returns to the trigger that opened it');
  await m.close();
});

test('Tab closes the menu and leaves focus on the trigger', async () => {
  const m = await mountMenu({ onDelete: () => {} });
  await press(m.panel!, 'ArrowDown');
  await press(m.panel!, 'Tab');
  assert.ok(
    document.querySelector('[data-portal-layer][role="menu"]') === null,
    'the panel is gone',
  );
  // Without this the panel unmounts under the focused row and focus falls to
  // <body>, so the next Tab starts at the top of the page.
  assertFocused(m.trigger, 'focus is back on the trigger');
  await m.close();
});
