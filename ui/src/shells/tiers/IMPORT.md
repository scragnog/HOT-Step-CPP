# Tiers shell: import record

The Tiers Create page is developed in `ui-next/` (PR #393, MIT, by iRedsneth). That folder stays the page's source and
test bench: its `npm run check` compares the requests the page builds against the real Create page. This shell is
generated from it. Do not edit `app/`, `definitions/`, `derive/` or `derive.ts` here.

## Source

`ui-next/src` at `2c32586e` (the PR head, merged as `28a69620`), plus this repo's later edits to `ui-next/`
(`git log -- ui-next`).

## Updating

1. Change the page in `ui-next/` and keep `cd ui-next && npm run check` green.
2. `cd ui && node scripts/import-tiers.mjs`
3. `npx tsc -b`, `npx eslint src/shells/tiers` and `npm run check:skins` from `ui/`.

`node scripts/import-tiers.mjs --check` fails when this copy differs from a fresh import.

## What the importer does

- Copies `ui-next/src/{app,definitions,derive}` and `derive.ts` as they are, apart from the rules below.
- CSS, so the page passes the shell rules (`docs/dev/skins.md#shell-skins`):
  - every selector is scoped to `[data-shell="tiers"] .tiers-page`;
  - `:root` token blocks move to `[data-shell="tiers"]`, and `:root[data-theme="dark"]` to `.dark [data-shell="tiers"]`;
  - `@media (prefers-color-scheme: dark)` blocks are dropped, since the host resolves System into `.dark`;
  - `html` and `body` selectors, including their state classes (`running`, `calm`, `kbnav`, `dnd`, `tier-morph`,
    `logs-open`, `scrubbing`, `theme-switching`), become `.tiers-page`;
  - the 51 keyframes are renamed `tiers-<name>`, and the 4 registered properties (`--fp`, `--rw`, `--sa`, `--kp`) become
    `--tiers-<name>` in the CSS and the code;
  - a selector that would reach a sibling of the page root (`body + .x`) fails the import.
- Code, counted per file in the script (a changed count fails the import):
  - the calls that put classes, the logs height, the tooltip or the drag image on `<html>` or `<body>`, or read tokens
    from `<html>`, use `host/page.ts` `tiersPage()` instead;
  - the page is its own scroller (the host locks the document's scrolling), so the window's scroll reads and writes
    (`scrollX`, `scrollY`, `scrollTo`, `scrollBy`, the document's `scrollHeight` and `clientWidth`) are the page's, and
    the min-height hold during a re-layout holds `#app` (`holdHeight`);
  - the features' module-level `addEventListener` calls on document and window go through `host/events.ts`
    `tiersListen`: each hears only events from the page (or the document itself), and all are attached while the page
    is mounted and removed when it unmounts. A window scroll listener hears the page's scroll.
- Exact replacements, each of which must match once: `app/shell/TopBar.tsx` takes the host theme switch and loses the
  concept-notes button; `App.tsx` answers only keys pressed in the page; the score preview's scrim is heard on the
  document (the scrim is drawn after the module loads); the toast follows the page's scroll; `focus-ring.ts` quiets
  script focus only for the page's own elements.

## Left out

- `app/main.tsx`: `index.tsx` replaces it.
- `app/testing/compat*`: the test build's compatibility layer. `testing/gallery.ts` and `testing/standins.ts` stay,
  because `model/index.ts` imports them (they are only used when `MODE === 'test'`).
- `app/features/notes*` and `app/i18n/words/notes.ts`: the concept's design notes, which the app does not ship (decided 2026-11-26).
- `app/shell/Theme.tsx`: `host/Theme.tsx` replaces it, on skin-api `useTheme()`.

## Hand-written layer

- `index.tsx`: the shell root. It draws the concept's document skeleton (`ui-next/index.html`) inside `.tiers-page`,
  then mounts the page in `#app` once the skeleton is in the document.
- `host/page.ts`: the page root that stands in for `<html>` and `<body>`, and the page's scroller.
- `host/events.ts`: the features' document and window listeners, scoped to the mounted page.
- `host/page.css`: makes the page a scroller of the window's height, after the concept's CSS.
- `host/Theme.tsx`: the theme switch, on the host's theme.
- `host/reset.css`: puts the browser's defaults back inside the page, ahead of the concept's CSS. Tailwind's
  preflight would otherwise remove margins the concept relies on, such as the paragraph spacing in the Workflows rail.
  SVG is left out, because `all: revert` would also drop its presentation attributes.
- `host/nav.tsx` and `host/language.tsx` (S5): the page's navigation, and the page following the app's language.
- `host/services/`: the real server behind the page's service boundary. `index.ts` registers each service: `generate` is real
  (ACE only; other engines are refused at submit). `models`, `lists`, `adapters` and `logs` have a `register*` and a
  `use*Bridge` each. `seeds` and `profiles` use skin-api's shared server records.
- `host/bridge.tsx`: calls the skin-api hooks and feeds the services; `host/player.ts`: an `<audio>` that follows the page's player.

## Known gaps

- Fonts: `ui-next/index.html` loads Geist, Bricolage Grotesque, Share Tech Mono and Caveat from Google. A shell cannot,
  so the page uses the concept's metric-matched local fallbacks (Segoe UI or Arial). Text is a little wider and heavier
  than the standalone page. Vendoring the woff2 files here is a follow-up, after a licence check.
- Storage. Tiers and Classic share seeds and per-engine profiles. Saving in the Workflows panel writes the active
  engine's profile. Classic loads the preset fields it supports. Tiers stores and restores the tier, module order,
  pedalboard and desk settings in its `_tiers` profile metadata. Loading a Classic profile applies its mapped settings
  to the current Tiers layout. Tiers-only controls without preset fields stay in that metadata. The Tiers panel
  lists server profiles by engine. Grouped revisions and standalone revision-file import remain in `ui-next`.
- On first load, Tiers offers to upload records from the old browser store and lets you download the originals. Old
  workflows without settings upload as layout-only profiles for the last desk's engine (ACE-Step if absent). Old
  revisions upload as individual profiles for their own engines. Save names that already exist get a numbered suffix
  unless the same record was already uploaded. Seeds above the server's safe integer limit and records that fail
  validation stay in the browser originals. Drafts, the desk autosave and preferences still use `hotstep.*` keys.
  Tiers renames seeds by saving the new name and deleting the old one. The new name must differ by more than letter case.
- Language: `host/language.tsx` (S5) points the page's i18next instance at the app's language (skin-api
  `useLanguage()`), but the page has an English table only, so its text stays English until someone translates it.
  A language switch is not a bug in the page.
- Two MutationObservers (`motion-blocks.ts`, `motion-kicks.ts`) still watch the whole document. They act only on the
  page's own selectors.
