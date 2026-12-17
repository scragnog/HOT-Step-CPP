// kit-sheet.tsx — the kit gallery as one self-contained HTML file.
//
// The interactive gallery (`/kit`, src/components/shared/kit/KitGallery.tsx) needs
// the Vite dev server and a browser. This prints the same gallery to a single file
// that opens offline, can be diffed between two revisions, and can be attached to a
// PR — option B ("a local HTML sheet, like the ear-test"). It is
// the *same* JSX the gallery renders, so the sheet cannot drift from the page.
//
//   (cd ui && npm run kit:sheet)                            -> ui/kit-sheet.html
//   (cd ui && KIT_SHEET_OUT=/tmp/before.html npm run kit:sheet)  # the "before" copy
//
// Two modules cannot load outside Vite: `themes/registry.ts` and
// `app/shellRegistry.ts` call `import.meta.glob` at module scope, and `.css`
// side-effect imports need a bundler. Both are answered with the same stubs the
// component tests use. Skins therefore stay on the dev-server gallery; this sheet
// carries the layers a primitive's diff actually moves — dark/light, the four
// tints, and every control's forced hover/pressed/focus/disabled state.
//
// The CSS is compiled here with the project's own `index.css` + tailwind config,
// so the file references nothing at run time (the Google Fonts `@import` is
// stripped to keep it offline; the local font stack in the tokens takes over).

import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseHTML } from 'linkedom';
import autoprefixer from 'autoprefixer';
import postcss from 'postcss';
import React, { act } from 'react';
import tailwindcss from 'tailwindcss';

const uiDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
process.chdir(uiDir);

const stub = (body: string) => 'data:text/javascript,' + encodeURIComponent(body);

registerHooks({
  resolve(specifier, context, next) {
    if (/\.(css|svg|png|webp)$/.test(specifier) || specifier.endsWith('?url')) {
      return { url: stub('export default ""'), shortCircuit: true };
    }
    if (/(^|\/)themes\/registry$/.test(specifier)) {
      return {
        url: stub(`export const THEMES = [];
export const SKIN_KEY = 'hs-skin';
export const themesFor = () => [];
export const dropForeignSkin = () => {};
export const useSkin = () => ({ skin: null, setSkin: () => {} });`),
        shortCircuit: true,
      };
    }
    if (/(^|\/)shellRegistry$/.test(specifier)) {
      return {
        url: stub(`export const SHELLS = [];
export const isRegisteredShell = (id) => typeof id === 'string';
export const loadShell = async () => ({ default: () => null });`),
        shortCircuit: true,
      };
    }
    return next(specifier, context);
  },
});

// linkedom gives the modules a DOM; there is no layout, which only the mock
// layouts' resize handles would notice (they read zero boxes, as in the tests).
const { window, document } = parseHTML('<html><body></body></html>');
// linkedom has no layout, so nothing can observe a resize: the tab indicator
// measures its own button and settles at zero width, exactly as in the tests.
class InertResizeObserver {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
}

Object.assign(globalThis, {
  // tsx compiles these sources with the classic JSX runtime, so components that
  // omit `import React` resolve it from the global scope.
  React,
  window,
  document,
  IS_REACT_ACT_ENVIRONMENT: true,
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  ResizeObserver: InertResizeObserver,
});

// Real copy, not i18next's "no instance" fallback: several primitives carry
// `t()` defaults (ParamLabel's reset label), and an uninterpolated one would
// read as a kit defect in the sheet.
await import('../src/i18n/index.ts');
const { createRoot } = await import('react-dom/client');
const { KitGallery } = await import('../src/components/shared/kit/KitGallery.tsx');

const host = document.createElement('div');
document.body.appendChild(host);
const root = createRoot(host);
await act(async () => {
  root.render(React.createElement(KitGallery));
});
// One more turn so the gallery's own effects (font tokens on <html>) settle.
await act(async () => {
  await Promise.resolve();
});
const markup = host.innerHTML;
await act(async () => {
  root.unmount();
});

const config = (await import('../tailwind.config.js')).default as Record<string, unknown>;
const tailwindConfig = {
  ...config,
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'].map((glob) => {
    const [head, tail] = glob.split('/src/');
    return tail ? path.join(uiDir, head, 'src', tail) : path.join(uiDir, glob);
  }),
};
const source = readFileSync(path.join(uiDir, 'src/index.css'), 'utf8').replace(
  '@import url(\'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap\');',
  '/* Google Fonts import stripped: this sheet must render offline. */',
);
const compiled = await postcss([tailwindcss(tailwindConfig), autoprefixer]).process(source, {
  from: path.join(uiDir, 'src/index.css'),
});

const rev = execFileSync('git', ['rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim();
const dirty =
  execFileSync('git', ['status', '--porcelain', '--', 'src', 'tailwind.config.js'], {
    encoding: 'utf8',
  }).trim().length > 0
    ? ' + local changes'
    : '';
const buttons = (markup.match(/<button/g) ?? []).length;
const sections = (markup.match(/<h3 /g) ?? []).length;
if (buttons < 50 || sections < 10) {
  throw new Error(
    `kit-sheet: the gallery rendered ${sections} sections and ${buttons} buttons; expected the full page. A stub is probably hiding a section.`,
  );
}

// Sheet chrome only. Every rule the kit itself needs comes from the compiled
// stylesheet; these four classes are the sheet's own frame so the page reads as
// an artifact rather than a bare dump.
const chrome = `
  body { margin: 0; }
  .sheet-bar { position: sticky; top: 0; z-index: 50; display: flex; flex-wrap: wrap;
    gap: 0.75rem 1.5rem; align-items: center; padding: 0.6rem 1.5rem;
    background: #0b0b0d; color: #e4e4e7; border-bottom: 1px solid #27272a;
    font: 12px/1.4 ui-sans-serif, system-ui, sans-serif; }
  .sheet-bar strong { font-size: 13px; }
  .sheet-bar .rev { color: #a1a1aa; font-family: ui-monospace, monospace; }
  .sheet-bar .spacer { flex: 1; }
  .sheet-bar button { font: inherit; padding: 0.2rem 0.55rem; border-radius: 0.375rem;
    border: 1px solid #3f3f46; background: #18181b; color: inherit; cursor: pointer; }
  .sheet-bar button[aria-pressed='true'] { background: #f4f4f5; color: #18181b; border-color: #f4f4f5; }
  .sheet-bar .note { color: #a1a1aa; }
  html:not(.dark) .sheet-bar { background: #fafafa; color: #18181b; border-color: #e4e4e7; }
  html:not(.dark) .sheet-bar button { background: #fff; border-color: #d4d4d8; }
  html:not(.dark) .sheet-bar button[aria-pressed='true'] { background: #18181b; color: #fafafa; border-color: #18181b; }
  html:not(.dark) .sheet-bar .rev, html:not(.dark) .sheet-bar .note { color: #52525b; }
`;

const html = `<!doctype html>
<html lang="en" class="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>UI kit sheet — ${rev}${dirty}</title>
<style>${compiled.css}</style>
<style>${chrome}</style>
</head>
<body>
<header class="sheet-bar">
  <strong>UI kit sheet</strong>
  <span class="rev">${rev}${dirty} · ${sections} sections · ${buttons} buttons</span>
  <span class="note">one file, no server — compare two revisions by generating a sheet from each</span>
  <span class="spacer"></span>
  <span>Theme</span>
  <button type="button" data-theme="dark" aria-pressed="true">Dark</button>
  <button type="button" data-theme="light" aria-pressed="false">Light</button>
  <span>Tint</span>
  <button type="button" data-tint="amber" aria-pressed="true">Amber</button>
  <button type="button" data-tint="teal" aria-pressed="false">Teal</button>
  <button type="button" data-tint="violet" aria-pressed="false">Violet</button>
  <button type="button" data-tint="rose" aria-pressed="false">Rose</button>
</header>
<main id="sheet" data-tint="amber">${markup}</main>
<script>
  // The gallery's interactive tint/theme switchers are React state; a static
  // print needs them back as attributes. Everything else on the page is inert.
  var html = document.documentElement;
  var sheet = document.getElementById('sheet');
  document.querySelectorAll('[data-theme]').forEach(function (b) {
    b.addEventListener('click', function () {
      html.classList.toggle('dark', b.dataset.theme === 'dark');
      document.querySelectorAll('[data-theme]').forEach(function (x) {
        x.setAttribute('aria-pressed', String(x === b));
      });
    });
  });
  document.querySelectorAll('[data-tint]').forEach(function (b) {
    b.addEventListener('click', function () {
      sheet.setAttribute('data-tint', b.dataset.tint);
      document.querySelectorAll('[data-tint]').forEach(function (x) {
        x.setAttribute('aria-pressed', String(x === b));
      });
    });
  });
</script>
</body>
</html>
`;

const out = process.env.KIT_SHEET_OUT
  ? path.resolve(process.env.KIT_SHEET_OUT)
  : path.join(uiDir, 'kit-sheet.html');
mkdirSync(path.dirname(out), { recursive: true });
writeFileSync(out, html);
const shown = out.startsWith(uiDir + path.sep) ? path.relative(uiDir, out) : out;
console.log(
  `kit-sheet: ${shown} — ${sections} sections, ${buttons} buttons, ` +
    `${(html.length / 1024).toFixed(0)} kB, rev ${rev}${dirty}`,
);
