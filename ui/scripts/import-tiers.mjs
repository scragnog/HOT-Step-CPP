// import-tiers.mjs — builds the Tiers shell skin from ui-next/ (ui/src/shells/tiers/IMPORT.md).
//   node scripts/import-tiers.mjs           rewrite the imported copy
//   node scripts/import-tiers.mjs --check   exit 1 when the committed copy differs from a fresh import
// ui-next/ stays the page's source and test bench. This copies src/{definitions,derive,app} and src/derive.ts into
// ui/src/shells/tiers/, scopes the CSS to the shell rules (docs/dev/skins.md#shell-skins) and applies a short list of
// code replacements, each of which must match exactly as often as written or the import fails. The hand-written host
// layer (index.tsx, manifest.json, IMPORT.md, host/) is never touched.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import postcss from 'postcss';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(HERE, '../../ui-next/src');
const OUT = path.resolve(HERE, '../src/shells/tiers');
const ID = 'tiers';
const GENERATED = ['app', 'definitions', 'derive', 'derive.ts'];

// Left out: the standalone entry (index.tsx replaces it), the test build's compatibility layer, the concept's design
// notes (Rob, 2026-11-26) and the theme switch (host/Theme.tsx replaces it, on the host's theme).
const EXCLUDE = [
  /^app\/services\/mock\/index\.ts$/, // Standalone registration. The shell loads its own services.
  /^app\/main\.tsx$/,
  /^app\/testing\/compat(\.ts|\/)/,
  /^app\/features\/notes[^/]*$/,
  /^app\/i18n\/words\/notes\.ts$/,
  /^app\/shell\/Theme\.tsx$/,
];

// What the concept puts on <html> and <body> goes on the page root (host/page.ts), so it stays inside the shell. The
// page root is also the page's scroller (the host locks the document), so the window's scroll reads and writes are its.
// The features' module-level listeners on document and window go through host/events.ts, which scopes them to the
// mounted page.
const PAGE = 'tiersPage()';
const toPage = [
  [/document\.(?:documentElement|body)\.classList/g, `${PAGE}.classList`],
  [/getComputedStyle\(document\.documentElement\)/g, `getComputedStyle(${PAGE})`],
  [/document\.documentElement\.style\.setProperty\(/g, `${PAGE}.style.setProperty(`],
  [/document\.body\.appendChild\((tip|wrap)\)/g, `${PAGE}.appendChild($1)`],
  [/const root = document\.documentElement;/g, `const root = ${PAGE};`],
  [/const html = document\.documentElement,/g, `const html = ${PAGE},`],
  [/html\.style\.minHeight = html\.scrollHeight \+ 'px'/g, 'holdHeight(true)'],
  [/html\.style\.minHeight = ''/g, 'holdHeight(false)'],
  [/document\.documentElement\.(clientWidth|scrollHeight)/g, `${PAGE}.$1`],
  [/(?<![\w.$])scrollX(?![\w$])/g, `${PAGE}.scrollLeft`],
  [/(?<![\w.$])scrollY(?![\w$])/g, `${PAGE}.scrollTop`],
  [/(?<![\w.$])scroll(To|By)\(/g, `${PAGE}.scroll$1(`],
  // a listener added anywhere on an unindented line is the module's own, added when it loads
  [/(?<=^(?:\S[^\n]*)?)(?<![\w.$])document\.documentElement\.addEventListener\(/gm, 'tiersListen(document.documentElement, '],
  [/(?<=^(?:\S[^\n]*)?)(?<![\w.$])document\.addEventListener\(/gm, 'tiersListen(document, '],
  [/(?<=^(?:\S[^\n]*)?)(?<![\w.$])addEventListener\(/gm, 'tiersListen(window, '],
];
// the host names a rewritten file may call, and where they live
const HOST = { tiersPage: 'host/page.ts', holdHeight: 'host/page.ts', tiersListen: 'host/events.ts', fromPage: 'host/events.ts' };
// How often each file matches the patterns above, all patterns together. A changed count fails the import
// (--counts prints the current ones).
const PAGE_COUNTS = {
  'app/desk/layout.ts': 14, 'app/desk/ring.ts': 1, 'app/desk/stage.ts': 1, 'app/features/adapters.tsx': 1,
  'app/features/desk-tabs.ts': 4, 'app/features/dnd.tsx': 11, 'app/features/field-undo.ts': 4,
  'app/features/file-drop.ts': 2, 'app/features/focus-ring.ts': 5, 'app/features/generate.tsx': 1,
  'app/features/grip-menu.tsx': 1, 'app/features/hit-areas.ts': 1, 'app/features/layers.ts': 1,
  'app/features/logs-dock.ts': 2, 'app/features/motion-blocks.ts': 1, 'app/features/motion-kicks.ts': 6,
  'app/features/motion.ts': 2, 'app/features/picker-keys.ts': 2, 'app/features/pop.ts': 6,
  'app/features/prompt-tools.ts': 1, 'app/features/refs-more.tsx': 1, 'app/features/screens.tsx': 1,
  'app/features/tooltips.ts': 13, 'app/features/touch.ts': 5, 'app/generate/GoBar.tsx': 1,
  'app/generate/SongMenu.tsx': 8, 'app/kit/motion.ts': 1, 'app/parts/Dropdown.tsx': 1, 'app/parts/Repaint.tsx': 1,
  'app/parts/textGrow.ts': 8, 'app/shell/Toast.tsx': 1, 'app/shell/placeToast.ts': 1, 'app/shell/tier.ts': 10,
  'app/store/workflows.ts': 1,
};
// Exact replacements: [file, find, replace]. Each find must occur exactly once.
const EDITS = [
  ['app/shell/TopBar.tsx', "import { Theme } from './Theme.tsx';", "import { Theme } from '../../host/Theme.tsx';"],
  ['app/shell/TopBar.tsx', "import { openNotes } from '../features/notes-open.ts';\n", ''],
  ['app/shell/TopBar.tsx', `<button className="pill-btn" id="notesBtn" onClick={() => openNotes()}>{say(ui('notes'))}</button>`, ''],
  // the page's keys answer only keys pressed in the page (host/events.ts fromPage), not in a classic page beside it
  ['app/App.tsx', "addEventListener('keydown', dispatchKey);\n    return () => removeEventListener('keydown', dispatchKey);",
    "const keys = (e: KeyboardEvent) => { if (fromPage(e)) dispatchKey(e); };\n    addEventListener('keydown', keys);\n    return () => removeEventListener('keydown', keys);"],
  // the score preview's scrim is drawn by React after this module loads: listen on the document for a press on it
  ['app/features/score-preview.tsx', "document.getElementById('scoreModal')?.addEventListener('click', e => { if (e.target === e.currentTarget) close(); });",
    "tiersListen(document, 'click', (e: MouseEvent) => { if ((e.target as Element | null)?.id === 'scoreModal') close(); });"],
  // the toast's placement follows the page's scroll, which reaches window only in the capture phase
  ['app/shell/placeToast.ts', "addEventListener('scroll', scroll, { passive: true });", "addEventListener('scroll', scroll, { passive: true, capture: true });"],
  ['app/shell/placeToast.ts', "removeEventListener('scroll', scroll);", "removeEventListener('scroll', scroll, { capture: true });"],
  // focus moved by script is made quiet only for the page's own elements
  ['app/features/focus-ring.ts', "if (pointerLast && !(o && 'focusVisible' in o) && !this.matches?.(TYPED))",
    "if (pointerLast && !(o && 'focusVisible' in o) && !this.matches?.(TYPED) && tiersPage().contains(this))"],

  // the prompt card's presets are the app's shared style presets (a manager, the user's own, the built-ins), not the concept's list
  ['app/features/prompt-presets.tsx', "presetStep, STYLE_PRESETS } from '../../derive.ts';", "presetStep, promptModel } from '../../derive.ts';"],
  ['app/features/prompt-presets.tsx', "import { apply, tell } from './prompt-tools.ts';\n", "import { apply, tell } from './prompt-tools.ts';\nimport { STYLE_PRESETS } from '@/components/create/stylePresetData';\nimport { StylePresetManager, useStylePresets } from '@/components/create/stylePresetManager';\nimport { useTranslation } from 'react-i18next';\n"],
  ['app/features/prompt-presets.tsx', "export function PresetsBody() {\n", "export function PresetsBody() {\n  const { t } = useTranslation();\n  const { entries } = useStylePresets();\n  const caption = useModel(s => promptModel(ix, KEY, s.desk).shown, 'presets-caption');\n"],
  ['app/features/prompt-presets.tsx', "      <h4>{say(msg('presets.title'))}</h4>\n      <div className=\"presets\">{STYLE_PRESETS.map(p => <button key={p} type=\"button\" data-preset2={p} onClick={() => preset(p)}>{p}</button>)}</div>\n",
    "      <StylePresetManager caption={caption} />\n      {entries.length > 0 && <><h4>{t('stylePresets.mine', 'My presets')}</h4><div className=\"presets\">{entries.map(p => <button key={p.key} type=\"button\" onClick={() => preset(p.body.value)}>{p.body.label}</button>)}</div></>}\n      <h4>{t('stylePresets.builtins', 'Built-in presets')}</h4>\n      <div className=\"presets\">{STYLE_PRESETS.map(p => <button key={p.id} type=\"button\" data-preset2={p.value} onClick={() => preset(p.value)} title={p.value}>{p.label}</button>)}</div>\n"],
  // what is not wired to the server is not offered (host/wired.ts): engine cards, and modules on a simulated service
  ['derive/vram.ts', "import { ENGINES, engineName } from '../definitions/engines.ts';", "import { ENGINES, engineName } from '../definitions/engines.ts';\nimport { WIRED_ENGINES } from '../host/wired.ts';"],
  ['derive/vram.ts', "cards: ENGINES.map(e => {", "cards: ENGINES.filter(e => WIRED_ENGINES.includes(e.id)).map(e => {"],
  ['app/model/index.ts', "import { gallery } from '../testing/gallery.ts';", "import { HIDDEN_MODULES } from '../../host/wired.ts';\nimport { gallery } from '../testing/gallery.ts';"],
  ['app/model/index.ts', "d.kind === 'module' && !d.builtIn && !d.source && !d.board).sort", "d.kind === 'module' && !d.builtIn && !d.source && !d.board && !HIDDEN_MODULES.has(d.id)).sort"],
  // a workflow, a saved desk or a revision cannot bring back what is not wired either
  ['derive/workflows.ts', "import { FACTORY_REVISIONS, FACTORY_WORKFLOWS } from '../definitions/factory.ts';", "import { FACTORY_REVISIONS, FACTORY_WORKFLOWS } from '../definitions/factory.ts';\nimport { HIDDEN_MODULES } from '../host/wired.ts';"],
  ['derive/workflows.ts', "return d?.kind === 'module' && !d.builtIn && !d.source; });", "return d?.kind === 'module' && !d.builtIn && !d.source && !HIDDEN_MODULES.has(d.id); });"],
  ['derive/records.ts', "import { ENGINE_IDS, engineName } from '../definitions/engines.ts';", "import { ENGINE_IDS, engineName } from '../definitions/engines.ts';\nimport { WIRED_ENGINES } from '../host/wired.ts';"],
  ['derive/records.ts', "(kind === 'module' ? d.kind === 'module' : d.kind !== 'module')));", "(kind === 'module' ? d.kind === 'module' && !HIDDEN_MODULES.has(d.id) : d.kind !== 'module')));"],
  ['derive/records.ts', "import { WIRED_ENGINES } from '../host/wired.ts';", "import { HIDDEN_MODULES, WIRED_ENGINES } from '../host/wired.ts';"],
  ['app/store/workflows.ts', "const d = useWf.getState().drafts.find(x => x.id === id); if (!d) return;\n  const from = now(), moved = onEngine(from, d.engine)", "const d = useWf.getState().drafts.find(x => x.id === id); if (!d) return;\n  if (!WIRED_ENGINES.includes(d.engine)) { toast(`${engineName(d.engine)} is not wired to the server in this theme yet.`); return; }\n  const from = now(), moved = onEngine(from, d.engine)"],
  ['derive/records.ts', "const engine: EngineId = ENGINE_IDS.includes(x.engine) ? x.engine : 'ace';", "const engine: EngineId = ENGINE_IDS.includes(x.engine) && WIRED_ENGINES.includes(x.engine) ? x.engine : 'ace';"],
  ['app/store/workflows.ts', "import { engineName } from '../../definitions/engines.ts';", "import { engineName } from '../../definitions/engines.ts';\nimport { WIRED_ENGINES } from '../../host/wired.ts';"],
  ['app/store/workflows.ts', "const st = useWf.getState(), r = findRevision(st.saved, id, user); if (!r) return;\n  const w =", "const st = useWf.getState(), r = findRevision(st.saved, id, user); if (!r) return;\n  if (!WIRED_ENGINES.includes(r.engine)) { toast(`${engineName(r.engine)} is not wired to the server in this theme yet.`); return; }\n  const w ="],
];

const rel = p => p.split(path.sep).join('/');
const walk = dir => fs.readdirSync(dir, { withFileTypes: true }).flatMap(e => {
  const p = path.join(dir, e.name);
  return e.isDirectory() ? walk(p) : [p];
});
const fail = m => { console.error(`[import-tiers] ${m}`); process.exit(1); };

// ── CSS ──
const SHELL = `[data-shell="${ID}"]`, PAGE_SEL = `${SHELL} .${ID}-page`;
/** One selector, scoped: :root becomes the shell root (tokens), :root[data-theme="dark"] its .dark form, html and body
 *  the page root, and everything else sits under the page root. */
function scope(sel, where) {
  let s = sel.trim(), dark = false, m;
  if ((m = s.match(/^:root\[data-theme="dark"\]/))) { dark = true; s = s.slice(m[0].length); }
  else if ((m = s.match(/^:root(?![\w-])/))) s = s.slice(m[0].length);
  const pre = dark ? '.dark ' : '';
  if (s === '') return `${pre}${SHELL}`;
  const hb = s.match(/^\s*(?:html((?:\.[\w-]+)*))?(?:\s*body((?:\.[\w-]+)*))?(?=[\s:>+~]|$)/);
  let out;
  if (hb && hb[0].trim()) out = `${pre}${PAGE_SEL}${hb[1] ?? ''}${hb[2] ?? ''}${s.slice(hb[0].length)}`;
  else out = `${pre}${PAGE_SEL}${/^\s/.test(s) ? '' : ' '}${s}`;
  // a sibling of the page root would sit outside the shell's page (body + .x)
  if (/^[^\s>+~]*\s*[+~]/.test(out.slice(pre.length + PAGE_SEL.length))) fail(`${where}: selector "${sel}" reaches a sibling of the page root`);
  const rest = out.slice(pre.length + PAGE_SEL.length).replace(/\[[^\]]*\]/g, '[]').replace(/"[^"]*"|'[^']*'/g, '');
  if (/:root|data-theme|(^|[^\w.#-])(html|body)(?![\w-])/.test(rest)) fail(`${where}: cannot scope selector "${sel}"`);
  return out;
}

function rewriteCss(text, where, names) {
  const root = postcss.parse(text);
  root.walkAtRules(a => {
    const n = a.name.toLowerCase();
    if (n === 'media' && /prefers-color-scheme/.test(a.params)) {
      // the host resolves System to .dark or not, so the media twins of the [data-theme="dark"] rules go
      if (!/^\(\s*prefers-color-scheme:\s*dark\s*\)$/.test(a.params.trim())) fail(`${where}: unexpected @media ${a.params}`);
      a.remove();
    } else if (n === 'keyframes') a.params = `${ID}-${a.params.trim()}`;
  });
  root.walkRules(r => {
    if (r.parent?.type === 'atrule' && r.parent.name.toLowerCase() === 'keyframes') return;
    r.selectors = r.selectors.map(s => scope(s, where));
  });
  root.walkDecls(d => {
    if (/^(-webkit-)?animation(-name)?$/i.test(d.prop)) d.value = d.value.split(/([\s,]+)/).map(t => (names.keyframes.has(t) ? `${ID}-${t}` : t)).join('');
  });
  return root.toString();
}

// ── build the copy ──
const files = new Map(); // rel path under OUT → content
const sources = GENERATED.flatMap(g => {
  const p = path.join(SRC, g);
  return fs.statSync(p).isDirectory() ? walk(p) : [p];
}).map(p => rel(path.relative(SRC, p))).filter(r => !EXCLUDE.some(x => x.test(r))).sort();
for (const r of sources) files.set(r, fs.readFileSync(path.join(SRC, r), 'utf8').replace(/\r\n/g, '\n'));

// names that are global in CSS: keyframes and registered properties take the shell's prefix
const names = { keyframes: new Set(), props: new Set() };
for (const [r, t] of files) if (r.endsWith('.css')) {
  for (const m of t.matchAll(/@keyframes\s+([\w-]+)/g)) names.keyframes.add(m[1]);
  for (const m of t.matchAll(/@property\s+--([\w-]+)/g)) names.props.add(m[1]);
}
const propRe = names.props.size ? new RegExp(`--(${[...names.props].join('|')})(?![\\w-])`, 'g') : null;
// a keyframe name in the code (an animationName test, a style.animation) would miss the rename: refuse it
for (const [r, t] of files) if (/\.tsx?$/.test(r)) {
  if (/animationName/.test(t)) fail(`${r}: reads animationName; keyframe names are renamed, add a replacement`);
  for (const m of t.matchAll(/animation\s*[=:]\s*['"`]([\w-]+)/g)) if (names.keyframes.has(m[1])) fail(`${r}: names the keyframes "${m[1]}" in code; add a replacement`);
}

for (const [r, t0] of files) {
  let t = t0;
  if (propRe) t = t.replace(propRe, `--${ID}-$1`);
  if (r.endsWith('.css')) t = rewriteCss(t, r, names);
  else if (/\.tsx?$/.test(r)) {
    let n = 0;
    for (const [re, to] of toPage) t = t.replace(re, (...a) => { n++; return a[0].replace(re, to); });
    if (process.argv.includes('--counts')) { if (n) console.log(`  '${r}': ${n},`); }
    else if (n !== (PAGE_COUNTS[r] ?? 0)) fail(`${r}: ${n} page-root replacement(s), expected ${PAGE_COUNTS[r] ?? 0}`);
  }
  files.set(r, t);
}
if (process.argv.includes('--counts')) process.exit(0); // a diagnostic: it neither checks nor writes
for (const r of Object.keys(PAGE_COUNTS)) if (!files.has(r)) fail(`${r}: listed for page-root replacements but not imported`);
for (const [r, find, to] of EDITS) {
  const t = files.get(r);
  if (t === undefined) fail(`${r}: not imported`);
  const n = t.split(find).length - 1;
  if (n !== 1) fail(`${r}: "${find.trim()}" found ${n} time(s), expected 1`);
  files.set(r, t.replace(find, to));
}
// each rewritten file imports the host names it now calls
for (const [r, t] of files) if (/\.tsx?$/.test(r)) {
  const used = Object.keys(HOST).filter(n => new RegExp(`(?<![\\w.$])${n}\\(`).test(t));
  const lines = [...new Set(used.map(n => HOST[n]))].map(f => {
    const spec = rel(path.relative(path.dirname(path.join(OUT, r)), path.join(OUT, f)));
    return `import { ${used.filter(n => HOST[n] === f).join(', ')} } from '${spec.startsWith('.') ? spec : './' + spec}';\n`;
  });
  if (lines.length) files.set(r, lines.join('') + t);
}
// an import of a left-out file would break the build later and less clearly: catch it here
for (const [r, t] of files) if (/\.tsx?$/.test(r)) for (const m of t.matchAll(/(?:from|import)\s*\(?\s*['"](\.[^'"]+)['"]/g)) {
  const target = rel(path.relative(OUT, path.resolve(path.dirname(path.join(OUT, r)), m[1])));
  if (target.startsWith('host/')) continue;
  if (target.startsWith('..')) fail(`${r}: imports "${m[1]}", outside the imported tree`);
  if (!files.has(target) && EXCLUDE.some(x => x.test(target))) fail(`${r}: imports the left-out "${target}"`);
}

// ── write or compare ──
const onDisk = GENERATED.flatMap(g => {
  const p = path.join(OUT, g);
  return !fs.existsSync(p) ? [] : fs.statSync(p).isDirectory() ? walk(p) : [p];
}).map(p => rel(path.relative(OUT, p)));

if (process.argv.includes('--check')) {
  const diff = [];
  for (const [r, t] of files) {
    const p = path.join(OUT, r);
    if (!fs.existsSync(p)) diff.push(`missing ${r}`);
    else if (fs.readFileSync(p, 'utf8').replace(/\r\n/g, '\n') !== t) diff.push(`differs ${r}`);
  }
  for (const r of onDisk) if (!files.has(r)) diff.push(`extra   ${r}`);
  if (diff.length) fail(`the shell's copy differs from a fresh import of ui-next (run node scripts/import-tiers.mjs):\n  ${diff.slice(0, 20).join('\n  ')}${diff.length > 20 ? `\n  (+${diff.length - 20} more)` : ''}`);
  console.log(`[import-tiers] ok: ${files.size} files match ui-next`);
} else {
  for (const g of GENERATED) fs.rmSync(path.join(OUT, g), { recursive: true, force: true });
  for (const [r, t] of files) {
    const p = path.join(OUT, r);
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, t);
  }
  console.log(`[import-tiers] wrote ${files.size} files to ui/src/shells/${ID}/ (${names.keyframes.size} keyframes, ${names.props.size} registered properties renamed)`);
}
