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
    `--tiers-<name>` in the CSS and the code.
- Code: the calls that put classes, the logs height, the tooltip or the drag image on `<html>` or `<body>` (or read
  tokens from `<html>`) use `host/page.ts` `tiersPage()` instead. Each file's count of these calls is listed in the
  script, so a changed count fails the import.
- Exact replacements, each of which must match once: `app/shell/TopBar.tsx` takes the host theme switch and loses the
  concept-notes button.

## Left out

- `app/main.tsx`: `index.tsx` replaces it.
- `app/testing/compat*`: the test build's compatibility layer. `testing/gallery.ts` and `testing/standins.ts` stay,
  because `model/index.ts` imports them (they are only used when `MODE === 'test'`).
- `app/features/notes*` and `app/i18n/words/notes.ts`: the concept's design notes, which the app does not ship (decided 2026-11-26).
- `app/shell/Theme.tsx`: `host/Theme.tsx` replaces it, on skin-api `useTheme()`.

## Hand-written layer

- `index.tsx`: the shell root. It draws the concept's document skeleton (`ui-next/index.html`) inside `.tiers-page`,
  then mounts the page in `#app` once the skeleton is in the document.
- `host/page.ts`: the page root that stands in for `<html>` and `<body>`.
- `host/Theme.tsx`: the theme switch, on the host's theme.
- `host/reset.css`: puts the browser's defaults back inside the page, ahead of the concept's CSS. Tailwind's
  preflight would otherwise remove margins the concept relies on, such as the paragraph spacing in the Workflows rail.
  SVG is left out, because `all: revert` would also drop its presentation attributes.
- `host/services/`: the real server behind the page's service boundary (S3 and S4). Until those land, `index.tsx`
  registers the simulated server (`app/services/mock`).

## Known gaps

- Fonts: `ui-next/index.html` loads Geist, Bricolage Grotesque, Share Tech Mono and Caveat from Google. A shell cannot,
  so the page uses the concept's metric-matched local fallbacks (Segoe UI or Arial). Text is a little wider and heavier
  than the standalone page. Vendoring the woff2 files here is a follow-up, after a licence check.
- Storage: the page keeps drafts, revisions, saved workflows and its preferences in `localStorage` under `hotstep.*`
  keys (`app/kit/storage.ts`, `app/store/stored.ts`, `app/store/desk-tabs.ts`), not through skin storage. Seeds and
  profiles move to the server in a later slice.
- Language: the page has English tables only, so it stays English whatever the app's language is.
- `html` rules that only make sense on the document (`scroll-padding`, the thin scrollbar) now sit on `.tiers-page`,
  where they do nothing.
