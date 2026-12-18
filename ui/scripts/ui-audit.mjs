#!/usr/bin/env node
// ui-audit.mjs — the UI checks that need a browser, with no browser package.
//
//   node scripts/ui-audit.mjs contrast [--threshold 3] [--json]
//   node scripts/ui-audit.mjs drawer
//   node scripts/ui-audit.mjs shots [--out <dir>]
//
// Chromium is already installed by Playwright's browser download
// (~/.cache/ms-playwright), and Node 22 has a WebSocket client, so the DevTools
// protocol is enough: no `playwright` dependency, no `npm install`. The script
// starts scripts/skin-preview.config.mjs itself (port 4174, every read stubbed)
// unless something already answers there, so no server and no engine are needed.
//
// `contrast` is a report, not a gate. It walks every visible text run, composites
// the backdrop it is actually painted on and prints the runs under the threshold
// grouped by the class string that produced them. `drawer` is a gate: it exits 1
// on a failed check. `shots` writes one PNG per skin, theme and route.
//
// What this settles is the mechanical half of a visual review: a colour that
// computes to 1.1:1, a focus trap that does not move, an overlay that survives a
// resize. Whether it looks right is still the human's call (validating-changes
// golden rule 8), and Tier 3 is still closed by them.
//
// One known false positive: `.settings-save-btn` on /settings. Its real backdrop
// is painted by a gradient, which the walk refuses to composite, so it lands on
// an opaque ancestor and prints a ratio that means nothing. The button is
// legible in both themes; ignore that row.

import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const UI_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const PORT = 4174;
const BASE = `http://127.0.0.1:${PORT}`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ── args ────────────────────────────────────────────────────────────────────
const argv = process.argv.slice(2);
const command = argv[0] ?? 'contrast';
const flag = (name, fallback = '') => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 && argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : fallback;
};
const has = (name) => argv.includes(`--${name}`);
const list = (name, fallback) => (flag(name) ? flag(name).split(',') : fallback);

const SKINS = list('skins', ['none', 'ice', 'ivory', 'neon', 'phosphor', 'retro', 'skeuo']);
const THEMES = list('themes', ['dark', 'light']);
const ROUTES = list('routes', ['/', '/library', '/settings', '/cover-studio']);
const THRESHOLD = Number(flag('threshold', '3'));
// Output goes to a temp folder, never into the repo: a run must not leave
// untracked files behind. `shots` prints where it wrote them.
const OUT = resolve(flag('out', join(tmpdir(), 'hotstep-ui-audit')));

// ── chromium ────────────────────────────────────────────────────────────────
// Playwright's download puts a full Chrome under a versioned folder; the layout
// differs per platform, so try each known one.
function findChrome() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  const roots = [
    join(homedir(), '.cache', 'ms-playwright'),
    join(homedir(), 'Library', 'Caches', 'ms-playwright'),
    join(homedir(), 'AppData', 'Local', 'ms-playwright'),
  ];
  const layouts = [
    'chrome-linux64/chrome',
    'chrome-linux/chrome',
    'chrome-mac/Chromium.app/Contents/MacOS/Chromium',
    'chrome-win/chrome.exe',
  ];
  for (const root of roots) {
    if (!existsSync(root)) continue;
    const versions = readdirSync(root)
      .filter((d) => d.startsWith('chromium-'))
      .sort()
      .reverse();
    for (const v of versions) {
      for (const rel of layouts) {
        const exe = join(root, v, rel);
        if (existsSync(exe)) return exe;
      }
    }
  }
  return null;
}

// ── the preview server ──────────────────────────────────────────────────────
let server = null;
async function ensureServer() {
  try {
    const r = await fetch(BASE + '/');
    if (r.ok) return;
  } catch {
    /* not up yet */
  }
  server = spawn('npx', ['vite', '--config', 'scripts/skin-preview.config.mjs'], {
    cwd: UI_ROOT,
    stdio: ['ignore', 'ignore', 'ignore'],
  });
  const t0 = Date.now();
  while (Date.now() - t0 < 60000) {
    try {
      const r = await fetch(BASE + '/');
      if (r.ok) return;
    } catch {
      /* still starting */
    }
    await sleep(300);
  }
  throw new Error(`the skin preview did not come up on ${BASE}`);
}

// ── the protocol ────────────────────────────────────────────────────────────
async function launchChrome(exe) {
  // A fresh profile every run: a killed Chrome leaves a DevToolsActivePort
  // behind, and the next run would read that dead port instead of its own.
  const profile = mkdtempSync(join(tmpdir(), 'ui-audit-profile-'));
  const child = spawn(
    exe,
    [
      '--headless=new',
      '--no-sandbox',
      '--disable-gpu',
      '--disable-dev-shm-usage',
      '--hide-scrollbars',
      '--mute-audio',
      '--no-first-run',
      '--no-default-browser-check',
      '--force-device-scale-factor=1',
      '--remote-debugging-port=0',
      `--user-data-dir=${profile}`,
      'about:blank',
    ],
    { stdio: ['ignore', 'ignore', 'pipe'] },
  );
  // Port 0 means Chrome picks one and writes it to DevToolsActivePort.
  const portFile = join(profile, 'DevToolsActivePort');
  const t0 = Date.now();
  while (Date.now() - t0 < 30000) {
    if (existsSync(portFile)) {
      const [port] = readFileSync(portFile, 'utf8').split('\n');
      if (port) return { child, port: Number(port), profile };
    }
    await sleep(150);
  }
  throw new Error('chromium did not open a debugging port');
}

async function connect(port) {
  const info = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
  const ws = new WebSocket(info.webSocketDebuggerUrl);
  await new Promise((res, rej) => {
    ws.onopen = res;
    ws.onerror = () => rej(new Error('could not open the DevTools socket'));
  });
  let id = 0;
  const pending = new Map();
  const listeners = [];
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) rej(new Error(`${msg.error.message} (${msg.error.code})`));
      else res(msg.result);
    } else if (msg.method) {
      for (const l of listeners) l(msg);
    }
  };
  return {
    send: (method, params = {}, sessionId) =>
      new Promise((res, rej) => {
        const mid = ++id;
        pending.set(mid, { res, rej });
        ws.send(JSON.stringify({ id: mid, method, params, ...(sessionId ? { sessionId } : {}) }));
      }),
    on: (fn) => listeners.push(fn),
    close: () => {
      try {
        ws.close();
      } catch {
        /* already gone */
      }
    },
  };
}

async function openPage(browser, { width = 1440, height = 900 } = {}) {
  const { targetId } = await browser.send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await browser.send('Target.attachToTarget', { targetId, flatten: true });
  const s = (m, p) => browser.send(m, p, sessionId);
  const logs = [];
  browser.on((msg) => {
    if (msg.sessionId !== sessionId) return;
    if (msg.method === 'Runtime.exceptionThrown') {
      const d = msg.params.exceptionDetails;
      logs.push(`exception: ${d.exception?.description ?? d.text}`);
    }
    if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
      logs.push('error: ' + msg.params.args.map((a) => a.value ?? a.description ?? a.type).join(' '));
    }
  });
  await s('Page.enable');
  await s('Runtime.enable');
  await s('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });

  const page = {
    logs,
    async goto(url, settle = 1800) {
      await s('Page.navigate', { url });
      const want = new URL(url).origin;
      const t0 = Date.now();
      while (Date.now() - t0 < 20000) {
        try {
          const st = await s('Runtime.evaluate', {
            expression: 'document.readyState + " " + location.origin',
            returnByValue: true,
          });
          const [ready, origin] = String(st.result.value).split(' ');
          if (origin === want && ready === 'complete') break;
        } catch {
          /* mid-navigation */
        }
        await sleep(150);
      }
      await sleep(settle);
    },
    async eval(fn, ...args) {
      const expression = `(${fn.toString()})(${args.map((a) => JSON.stringify(a)).join(',')})`;
      const r = await s('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
      if (r.exceptionDetails) {
        throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
      }
      return r.result.value;
    },
    async shot(file, fullPage = false) {
      const params = { format: 'png' };
      if (fullPage) {
        const m = await s('Page.getLayoutMetrics');
        const cs = m.cssContentSize ?? m.contentSize;
        Object.assign(params, {
          captureBeyondViewport: true,
          clip: { x: 0, y: 0, width: Math.ceil(cs.width), height: Math.min(Math.ceil(cs.height), 12000), scale: 1 },
        });
      }
      const { data } = await s('Page.captureScreenshot', params);
      writeFileSync(file, Buffer.from(data, 'base64'));
      return file;
    },
    async viewport(width, height) {
      await s('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
    },
    async key(key, code, keyCode) {
      for (const type of ['keyDown', 'keyUp']) {
        await s('Input.dispatchKeyEvent', { type, key, code, windowsVirtualKeyCode: keyCode, nativeVirtualKeyCode: keyCode });
      }
    },
    close: () => browser.send('Target.closeTarget', { targetId }),
  };
  return page;
}

// ── contrast ────────────────────────────────────────────────────────────────
// Runs in the page. Every text run, its computed colour, the backdrop it is
// actually painted on, and the ratio between them.
function auditRuns(threshold) {
  const parse = (c) => {
    const m = /rgba?\(([^)]+)\)/.exec(c || '');
    if (!m) return null;
    const p = m[1].split(/[,\s/]+/).filter(Boolean).map(Number);
    return { r: p[0], g: p[1], b: p[2], a: p[3] === undefined ? 1 : p[3] };
  };
  const lum = (c) => {
    const f = (v) => {
      v /= 255;
      return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
    };
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
  };
  const ratio = (a, b) => {
    const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
    return (x + 0.05) / (y + 0.05);
  };
  const over = (fg, bg) => ({
    r: fg.r * fg.a + bg.r * (1 - fg.a),
    g: fg.g * fg.a + bg.g * (1 - fg.a),
    b: fg.b * fg.a + bg.b * (1 - fg.a),
    a: 1,
  });
  // A gradient or an image on the way up makes the answer unknowable, so the run
  // is skipped rather than guessed at.
  const backdrop = (el) => {
    let cur = el;
    let acc = null;
    while (cur) {
      const cs = getComputedStyle(cur);
      if (cs.backgroundImage && cs.backgroundImage !== 'none') return null;
      const c = parse(cs.backgroundColor);
      if (c && c.a > 0) {
        acc = acc ? over(acc, c) : c;
        if (acc.a >= 0.999) return acc;
      }
      cur = cur.parentElement;
    }
    return null;
  };
  const out = [];
  for (const el of document.querySelectorAll('body *')) {
    const own = [...el.childNodes]
      .filter((n) => n.nodeType === 3)
      .map((n) => n.textContent.trim())
      .join(' ')
      .trim();
    if (!own) continue;
    const cs = getComputedStyle(el);
    if (cs.visibility === 'hidden' || cs.display === 'none' || Number(cs.opacity) === 0) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) continue;
    const fg = parse(cs.color);
    if (!fg || fg.a === 0) continue;
    const bg = backdrop(el);
    if (!bg) continue;
    const r = ratio(fg.a < 1 ? over(fg, bg) : fg, bg);
    if (r < threshold) {
      out.push({
        text: own.slice(0, 48),
        ratio: Math.round(r * 100) / 100,
        tag: el.tagName.toLowerCase(),
        cls: String(el.className || '').slice(0, 110),
        fg: cs.color,
        bg: `rgb(${[bg.r, bg.g, bg.b].map(Math.round).join(' ')})`,
      });
    }
  }
  return out;
}

async function runContrast(browser) {
  const findings = [];
  for (const skin of SKINS) {
    for (const theme of THEMES) {
      const page = await openPage(browser);
      await page.goto(BASE + '/', 600);
      await page.eval(
        (s, t) => {
          localStorage.setItem('hs-skin', s);
          localStorage.setItem('hs-theme', t);
          localStorage.setItem('hs-lang', 'en');
          return true;
        },
        skin,
        theme,
      );
      for (const route of ROUTES) {
        await page.goto(BASE + route, 2000);
        for (const r of await page.eval(auditRuns, THRESHOLD)) {
          findings.push({ skin, theme, route, ...r });
        }
      }
      await page.close();
    }
  }
  const groups = new Map();
  for (const f of findings) {
    const key = `${f.cls} || ${f.fg} on ${f.bg}`;
    const g = groups.get(key) ?? { ...f, n: 0, themes: new Set(), skins: new Set() };
    g.n += 1;
    g.themes.add(f.theme);
    g.skins.add(f.skin);
    g.ratio = Math.min(g.ratio, f.ratio);
    groups.set(key, g);
  }
  const rows = [...groups.values()].sort((a, b) => a.ratio - b.ratio);
  if (has('json')) {
    writeFileSync(join(OUT, 'contrast.json'), JSON.stringify(findings, null, 2));
  }
  console.log(
    `${findings.length} runs under ${THRESHOLD}:1 across ${rows.length} class/colour pairs ` +
      `(${SKINS.length} skins x ${THEMES.length} themes x ${ROUTES.length} routes)`,
  );
  for (const g of rows) {
    console.log(
      `${g.ratio.toFixed(2)} x${g.n} [${[...g.themes].join(',')}] ${g.tag}.${g.cls.slice(0, 70)}` +
        ` :: "${g.text.slice(0, 30)}" ${g.fg} on ${g.bg}`,
    );
  }
  return 0;
}

// ── drawer ──────────────────────────────────────────────────────────────────
// The four checks ui/scripts/check-drawer-focus.ts defines, without Playwright.
const TARGETS = [
  {
    name: 'Sidebar drawer',
    opener: 'button[aria-label="Open navigation"]',
    isOpen: () => !!document.querySelector('button[aria-label="Close navigation"]'),
    focusInside: () => {
      const c = document.querySelector('button[aria-label="Close navigation"]')?.closest('.fixed');
      return !!c && c.contains(document.activeElement);
    },
  },
  {
    name: 'Settings sheet',
    opener: 'button[aria-label="Settings"]',
    isOpen: () => !!document.querySelector('[role="dialog"][aria-label="Settings"]'),
    focusInside: () => {
      const d = document.querySelector('[role="dialog"][aria-label="Settings"]');
      return !!d && d.contains(document.activeElement);
    },
  },
];

function visibleOpener(selector) {
  const el = document.querySelector(selector);
  if (!el) return false;
  const r = el.getBoundingClientRect();
  return r.width > 0 && r.height > 0;
}
function focusOpener(selector) {
  const el = document.querySelector(selector);
  if (!el) return false;
  el.focus();
  el.click();
  return true;
}
function clickOpener(selector) {
  const el = document.querySelector(selector);
  if (!el) return false;
  el.click();
  return true;
}
function openerHasFocus(selector) {
  const el = document.querySelector(selector);
  return !!el && el === document.activeElement;
}
function activeDescription() {
  const a = document.activeElement;
  if (!a) return 'null';
  if (a === document.body) return 'body';
  const bits = [a.tagName.toLowerCase()];
  for (const k of ['role', 'aria-label']) {
    const v = a.getAttribute(k);
    if (v) bits.push(`${k}=${v}`);
  }
  return bits.join(' ');
}

async function runDrawer(browser) {
  const rows = [];
  const add = (t, vp, check, ok, val) =>
    rows.push({ t, vp, check, res: ok === null ? 'N/A' : ok ? 'PASS' : 'FAIL', val });

  for (const vp of [
    { width: 412, height: 915 },
    { width: 1400, height: 900 },
  ]) {
    const vpn = `${vp.width}x${vp.height}`;
    for (const t of TARGETS) {
      const page = await openPage(browser, vp);
      await page.goto(BASE + '/', 2200);
      if (!(await page.eval(visibleOpener, t.opener))) {
        for (const c of ['1 focus in', '2 Esc closes', '3 focus back']) add(t.name, vpn, c, null, 'opener hidden');
        await page.close();
        continue;
      }
      await page.eval(focusOpener, t.opener);
      await sleep(400);
      const open1 = await page.eval(t.isOpen);
      const inside = await page.eval(t.focusInside);
      add(t.name, vpn, '1 focus in', open1 && inside, `open=${open1} active=${await page.eval(activeDescription)}`);
      await page.key('Escape', 'Escape', 27);
      await sleep(400);
      const open2 = await page.eval(t.isOpen);
      add(t.name, vpn, '2 Esc closes', !open2, `open=${open2}`);
      const back = await page.eval(openerHasFocus, t.opener);
      add(t.name, vpn, '3 focus back', !open2 && back, `active=${await page.eval(activeDescription)}`);
      await page.close();
    }
  }

  for (const t of TARGETS) {
    const page = await openPage(browser, { width: 412, height: 915 });
    await page.goto(BASE + '/', 2200);
    if (!(await page.eval(visibleOpener, t.opener))) {
      add(t.name, '412->1400', '4 closes on desktop', null, 'opener hidden');
      await page.close();
      continue;
    }
    await page.eval(clickOpener, t.opener);
    await sleep(400);
    const before = await page.eval(t.isOpen);
    await page.viewport(1400, 900);
    await sleep(700);
    const after = await page.eval(t.isOpen);
    await page.viewport(412, 915);
    await sleep(500);
    const back412 = await page.eval(t.isOpen);
    add(
      t.name,
      '412->1400',
      '4 closes on desktop',
      before && !after && !back412,
      `open@412=${before} open@1400=${after} open@back412=${back412}`,
    );
    await page.close();
  }

  console.log('| target | viewport | check | result | values |');
  console.log('|---|---|---|---|---|');
  for (const r of rows) console.log(`| ${r.t} | ${r.vp} | ${r.check} | ${r.res} | ${r.val} |`);
  const failed = rows.filter((r) => r.res === 'FAIL').length;
  console.log(`\n${rows.length - failed}/${rows.length} checks passed`);
  return failed ? 1 : 0;
}

// ── shots ───────────────────────────────────────────────────────────────────
async function runShots(browser) {
  mkdirSync(OUT, { recursive: true });
  let n = 0;
  for (const skin of SKINS) {
    for (const theme of THEMES) {
      const page = await openPage(browser);
      await page.goto(BASE + '/', 600);
      await page.eval(
        (s, t) => {
          localStorage.setItem('hs-skin', s);
          localStorage.setItem('hs-theme', t);
          localStorage.setItem('hs-lang', 'en');
          return true;
        },
        skin,
        theme,
      );
      for (const route of ROUTES) {
        await page.goto(BASE + route, 2000);
        const slug = route === '/' ? 'create' : route.replace(/^\//, '').replace(/\//g, '-');
        await page.shot(join(OUT, `${skin}-${theme}-${slug}.png`), has('full'));
        n += 1;
      }
      const noise = page.logs.filter((l) => !/AudioContext|501|favicon/i.test(l));
      if (noise.length) console.log(`${skin}/${theme}: ${noise.slice(0, 3).join(' | ')}`);
      await page.close();
    }
  }
  console.log(`${n} screenshots in ${OUT}`);
  return 0;
}

// ── main ────────────────────────────────────────────────────────────────────
const exe = findChrome();
if (!exe) {
  console.error('No Chromium found. Set CHROME_PATH, or run `npx playwright install chromium`.');
  process.exit(2);
}
mkdirSync(OUT, { recursive: true });

let chrome = null;
let browser = null;
let code = 0;
try {
  await ensureServer();
  chrome = await launchChrome(exe);
  browser = await connect(chrome.port);
  if (command === 'contrast') code = await runContrast(browser);
  else if (command === 'drawer') code = await runDrawer(browser);
  else if (command === 'shots') code = await runShots(browser);
  else {
    console.error(`Unknown command "${command}". Use contrast, drawer or shots.`);
    code = 2;
  }
} catch (e) {
  console.error(e.message);
  code = 2;
} finally {
  browser?.close();
  chrome?.child.kill('SIGKILL');
  if (chrome?.profile) rmSync(chrome.profile, { recursive: true, force: true });
  server?.kill('SIGKILL');
}
process.exit(code);
