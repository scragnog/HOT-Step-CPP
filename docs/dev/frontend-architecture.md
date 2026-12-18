# Frontend architecture

How `ui/src/` is put together: the dependency rule, where each kind of code
goes, the contracts a change must not undo, the size budget, and the refactor
work still open. Every count here carries the date it was measured; the newest
are from 2026-12-16.

There are no ticket numbers. A change is described by what it touches, so a
reader arriving from outside needs nothing but this page and the code. What is
already done is in the code and in `git log`; this page keeps only what is
left.

## 1. The dependency rule

```
component  →  hook  →  model  →  store / query  →  service  →  contract
```

One direction only, with five hard boundaries:

| Boundary | Rule | Why |
|---|---|---|
| studio → studio | only through `components/shared/`, `queries/`, `stores/`, `services/`, `utils/` | two studios importing each other's internals makes either one impossible to move |
| service → React | never | `services/` is transport and wire adapters; a service that imports a store cannot be tested or reused by the queue |
| component → server state | through the query factories in `queries/<area>/` | one cache identity per resource |
| component → service | only a one-shot command with no cached identity (download, export, a song action), never a read | a read reached around `queries/` forks a second cache |
| store ↔ query | a store may read through query factories; a query may import a store only in the named projection bridges (`queries/shell-queue/projection.ts`, `queries/training-runs/{events,jobs}.ts`) | the bridge is the one place a poll or SSE stream folds server data into client state; everywhere else the two are siblings |

The studio boundary is enforced by `npm run check:boundaries`
(`ui/scripts/check-boundaries.mjs` against `ui/boundary-baseline.json`, 29
known cross-studio files, no new target). A new cross-studio import fails.

## 2. Where a file goes

| Folder | Owns | May import |
|---|---|---|
| `app/` | shell composition, runtime wiring, providers | anything |
| `components/shared/` | design-system primitives: `kit/`, `controls/`, `layout/`, `feedback/`, `overlays/` | `utils/`, types |
| `components/<studio>/` | studio UI, its `model/` (pure logic) and `hooks/` (React glue) | its own folder, `shared/`, `stores/`, `queries/`, `services/`, `utils/` |
| `hooks/` | generic React glue used by more than one studio (`usePersistedState`, `useEscapeKey`, `useInterval`) | `utils/`, types |
| `stores/` | client state and its persistence | `queries/` factories (read-only hydration), `services/` clients, `utils/` |
| `queries/` | server state: options factories, keys, invalidation | `services/`, types, and a store only inside a projection bridge |
| `services/` | HTTP transport and wire adapters, one domain per module | `server/src/contracts/` only |
| `utils/` | pure functions, no React, no I/O | types |
| `types.ts`, `server/src/contracts/` | shared shapes | — |

A pure model module is the default home for logic a component carries inline:
parsing, derivation, clamping, request assembly, decision tables. If it can be
called with arguments and return a value, it is not a component.

**Promotion to `components/shared/`.** A primitive is shared when two
independent call sites render the same shape, its name does not mention a
screen (`StatTile`, not `TrainingStatTile`), and it imports no studio, store or
query. It moves with the _second_ consumer's change. One importer is not
shared; zero importers means delete, not extend. A studio's own copy stays in
the studio until it meets that bar.

**When a domain folder would earn its place.** A domain (one per entity that
owns rules) is worth creating when at least two of these hold: its own API
module, its own persisted shape, invariants that hold across screens, or use by
more than one screen. A domain may import another only through its `index.ts`;
`app` is the only tier allowed to know that several domains exist, and `shared`
never imports a domain. No `domains/` folder exists or is planned.

## 3. Component shape

| Unit | Budget | Rule |
|---|---|---|
| A component file | ≤ 250 raw lines (hard gate 400) | above 250 it is a shell plus parts |
| A shell/container | ≤ 120 lines of JSX | it composes; it derives nothing |
| A hook | one concern, ≤ 150 lines | if it returns more than 15 fields it owns too much |
| A pure model module | no React, no I/O | callable from a test and from the store |
| A shared primitive | ≤ 3 variants, typed props | variants are props, never `className` copies |
| A component's props | ≤ 15 individual props | above it, split or pass one typed `<X>View` object |
| A function | cognitive complexity ≤ 15 | review threshold; ESLint `complexity` reports it |
| An `useEffect` | synchronises with something outside React | derived data, prop→state copies and reset-on-id live in render or a `key`, never an effect ([when not to use an effect](https://react.dev/learn/you-might-not-need-an-effect)) |

A studio folder after decomposition:

```
components/<studio>/
  <Studio>.tsx            shell: layout + which panel is active
  model/                  pure functions, decision tables, defaults
  hooks/                  effects, async jobs, subscriptions
  parts/                  one file per panel/stage/modal of this screen
  types.ts                shapes local to the studio
  constants.ts            option lists, step tables, storage keys
```

## 4. Contracts a change must not undo

1. **Reads** go through options factories in `queries/<area>/`, consumed as
   `useQuery({ ...factory, enabled })`. No inline query key.
2. **Invalidation** has one owner, `queries/invalidation.ts`, reached through
   the named `queryManager` groups. The ESLint rule `noDirectInvalidate`
   (`no-restricted-syntax`) fails a direct `invalidateQueries` elsewhere.
3. **Logging** has one sink per tier: `utils/log.ts` in the UI and
   `server/src/utils/log.ts` on the server (same four methods, scope prefix,
   `HOT_LOG_LEVEL`). `no-console` keeps a stray `console.*` out of `src/`;
   tests and the logger itself are exempt.
4. **Shared maths is imported, never re-derived.** Pure component maths lives
   in a plain `.ts` module, because `react-refresh/only-export-components`
   forbids extra exports from a `.tsx` component. Formatting, clamping,
   geometry and decision tables each have one home.
5. **Shared shapes have one declaration.** UI-only types live in
   `ui/src/types/`; wire types are imported from `server/src/contracts/`. The
   same exported name is not declared twice.
6. **One navigator.** `app/viewRoutes.ts` is the view-to-URL table, with each
   view's deep-link storage key; `app/navStore.ts` (`useAppNav`) holds
   `activeView` and `navigateTo`, so any component navigates without a prop and
   a plain module can call `useAppNav.getState().navigateTo(...)`. Nothing else
   pushes history or dispatches a synthetic `popstate`: `app/useViewRouting.ts`
   is the single `popstate` listener, and it lives in the shell.

## 5. Budget and the gates

Run from `ui/` unless stated:

| Command | Must report |
|---|---|
| `npx tsc -b` | clean |
| `npm test` | 152/152 UI test files; 247/247 on the server |
| `npm run lint:budget` | 0 errors, 0 warnings |
| `npm run check:index` | `utils 0/0`, `stores 0/0` errors under the two pilot flags |
| `npm run check:boundaries` | 29 known cross-studio files, no new target |
| `npm run dead-code` | ok: 0 unused files, 0 unused dependencies (unused exports are triaged below) |
| `npm run kit:sheet` | writes `ui/kit-sheet.html` (gitignored) for offline review |
| `node tools/docs/check-docs.mjs` (repo root) | `[check-docs] ok` |

**The 400-line allowlist only names files that fail it.** No file is
allowlisted as of 2026-12-15; every file is held to 400 counted lines. Some
files pass 400 raw lines, because `max-lines` counts neither comments nor
blanks.

## 6. What remains

Everything still open in this page is indexed with the rest of the repo's work in
[backlog.md](backlog.md). The split procedure and verification steps are in §7;
the order to take work is [backlog.md](backlog.md) § Take next, top down.

### Files still to split

No file remains on this list on 2026-12-15. `stores/trainingStore.ts` (475 raw
lines) is the composition root over `stores/training/`; its slice modules are
all under 400 and only the root grows when a slice is added.

### Shared primitives still to create

These are the units the splitting files keep re-emitting. Each is created by
the change that needs it and adopted per file afterwards; creating one for a
single call site is not shared code. Four of them already have their home and
are the pattern to copy: the grid chrome is `lyric-studio/shared/gridChrome.tsx`,
the song menu's chrome is `shared/songs/songActions/menuChrome.tsx`, the solver
and scheduler option lists are `global-bar/sampler/options.ts`, and the form
row's class recipes are `shared/layout/formField.ts`.

| To create | Why |
|---|---|
| `layout/{Stack,Row,Grid,Columns}.tsx` | layout classes are copied between studios: 626 full `className="…"` strings appear in two or more files (`flex items-center gap-2` alone in 68), counted on 2026-12-09 with generated `shells/` excluded |
| `layout/{Field,FormGrid}.tsx` | the form-field chrome (label, hint, error, reset) has no home; the three class recipes are now `layout/formField.ts` and the component is not built yet |
| `layout/Section.tsx` | a panel's `{header}` plus card markup is copied; exit: three adopters, no inline header block |
| `layout/FilterBar.tsx` | the library, the model manager and the adapter list each draw their own filter row |
| `layout/DataTable.tsx` + `layout/dataTable.ts` | `SongTable` and `SampleGrid` draw the same table: a `<colgroup>`, resize handles and a pinned actions column |
| `feedback/StatTile.tsx`, `StatGrid.tsx` | training cards and live runs render the same tile; the studio copy is `training-studio/shared/StatTiles.tsx`, so promotion follows the second studio |
| `controls/Button.tsx` | `kit/Button` is the styled body; no inline primary-button markup should be left |
| `hooks/useEntityCardMenu.ts` | albums and artists repeat the same card menu; the add menu is already in `gridChrome.tsx` |
| `hooks/useSongRow.ts` | `SongCard` and `SongItem` should pass one row view |
| `hooks/useResumedJob.ts` | repaint, stem-builder and cover studio each repeat the resume poll |

**Duplicate declarations.** Rule 5 of §4 holds for every shape that is
shared: `ThemeMode` (skin API), `SongParams` (re-exported by the reader),
`PresetData`, `SampleColDef`/`SampleColAlign`, `ColDef`/`ColAlign`,
`PreparePlaybackSource`, `CaptionSourceMode` and `STYLE_PRESETS`
(`create/stylePresetData.ts`, read by the Create picker and the Tiers shell
through `skin-api/presets.ts`) each have one declaration. The kit page keeps
its own `EmptyState` and `SongItem` beside the app's: different props and
styling, and the design-system page is their only caller. The kit's icon-only
button is `Button iconOnly`.

### Gated classes with sites left

| Gate | Remaining sites | Where they are |
|---|---|---|
| Judgement count, 15 guards | Bespoke async guards | `useAsyncEffect` owns the controller and the cancelled check; converted on 2026-12-15: `useServerHealthReload`, the player analysers (`WaveformPlayer`, `StreamSpectrum`, `SpectrumAnalyzer`), `useInstaPreview` and `AuthProvider`. `PipelineStageProgress` already observes its job through `useQuery`. Remaining: the generated tiers shells (`cards/aitk/useAitkJobs.ts` converted the joint card's restore on 2026-12-15) |
| Review, three callers | direct `useFocusTrap` callers | the `Modal` shell, `BottomSheet`, `MobilePlaylistOverlay`; new dialogs compose `Modal` |

### Needs something this checkout does not have

Each item is in [backlog.md](backlog.md) § Blocked on something this checkout
does not have.

### Per-file sweeps

These release nothing on their own, and each file carries its part as it is
touched:

- **Copy is localised**: 326 files call `useTranslation` across five locales,
  and the remaining multi-word JSX strings outside generated `shells/` are still literal English (20 files were localised on 2026-12-16).
  One pass would ship placeholder copy under four locales, so a file's strings
  move to `en.json` when that file is edited, with all five locales.
- **Dark/light parity**: an accent colour with a light-mode value and no
  `dark:` twin reads as a wash on its own tinted surface. Swept on 2026-12-09 by
  walking every text run in Chromium, comparing its computed colour with its
  composited backdrop, over the six skins plus the classic app, both themes and
  four routes (`/`, `/library`, `/settings`, `/cover-studio`). That sweep found
  356 runs under 3:1. The light-mode accent misses were ten files and now carry
  a `-600`/`-700` light value beside their `dark:` twin: the VRAM readout, the
  sidebar's section title, the terminal and activity tabs and the count badge,
  "Generate with AI", "Browse References", "Genius", `QueryError`, and the
  library's "Upload into Library". A re-run on 2026-12-09 reported **215**, and
  the settings tab strip (2.69 to 2.85:1 in light, `SettingsPanel.css`) is now
  `rgba(0,0,0,0.65)`, which reports **166**. What remains is the deliberate
  muted tier (`text-zinc-600` on a dark surface, 2.1 to 2.6), the two ABC score
  sheets (black on white because that is what abcjs draws), and one skin case
  the audit cannot attribute: `.settings-save-btn` reads 1.00 in both themes
  because a light skin paints the panel white under the classic chrome, which
  is a skin-token question, not a Tailwind one.
- **`shared/StemMixer`'s style-object palette** converts in a session with
  stems loaded, because its palette is dark-only and the parity sweep cannot
  see it without audio in it. The component is 142 lines now and applies a
  `styles` record from `shared/stem-mixer/stemMixerStyles.ts`, so the work is
  that record, not inline JSX.

### Dead code

`npm run dead-code` covers files and dependencies, and it is clean: no module
and no package is unused. `npm run dead-code:exports` reports 13 symbols:
10 exports and 3 types that nothing imports — it reported 172 before every
symbol that only its own file used stopped being exported. That list is the
first place to look before writing a helper, and it sorts into these classes:

| Class | Count | What to do |
|---|---|---|
| A client for a route the UI never calls | 7 | each wraps a route that works and a panel that does not exist yet: `/stream-sessions`' three (`getStreamSession` through `streamSessionOptions`, `streamRecording`, `streamRecordingExportUrl`), `recombineStems`, and the training defaults three (`getDatasetJson`, `getTrainingDefaults`, `putTrainingDefaults`). Counted 2026-12-16 |
| Unused component defaults and aliases | 3 exports, 2 types | `FlashCheckpointLadder`, `Mm3CheckpointLadder`, and `ScoredCheckpointLadder` default exports; `TrainingPreviewSource` and `Mm3Rung` types. Nothing imports them; remove them in a separate UI cleanup after checking for dynamic imports. Counted 2026-12-17 |
| The skin contract, which `knip.json` does not count as a consumer | 1 type | `Yue2Arrangement`: `ignoreIssues` hides `src/skin-api/**`, and its imports go with its exports |
| The generated tiers shells | 174, ignored | written by `scripts/import-tiers.mjs`, so everything they import is invisible to knip |

Five rules follow. A shape carries `export` only when another module
imports it; otherwise the next reader cannot tell API from internals. A
client whose route exists is not dead code — it is an unfinished feature
until its panel lands. A stream is split in one place: `services/sseFrames.ts`
reads the frames for every client, so a new one calls it rather than
splitting by hand. A symbol nothing calls is not automatically
removable: check what its doc comment promises before deleting. And a
report can be wrong: `knip.json` ignores the skin API and the generated
tiers, so what they import is invisible to it — read the callers before
deleting a line.

### Waiting on a trigger

- The model catalogue virtualises when a rendered list passes 200 rows (the
  registry holds 479 files, the largest rendered family is 125 rows).
- `useAppRuntime` returns one object carrying settings, queue, stream and update
  state, and every shell reads it. It splits into selectors, one shell group per
  change, but only after a render-hotspot report: changing the returned shape
  touches every shell at once.
- Test coverage lands where the debt is: `queries/` has 17 test files for 47
  modules, `stores/` 25 for 58. A module's test lands with its move; the store
  slice tests (`audioGenQueueStore` alone has 8) are the template. There is no
  coverage percentage to reach — a module either has its test or does not.
- `features/` (so `components/` stays presentation-only) is a rename over every
  studio folder, so it starts when a studio split can move the folders with it;
  the import gate shows no violation forcing it today.
- `components/shared/` is 87 files / 10,381 lines and is still a grab bag. The
  promotion rule in §2 says what belongs; it splits into
  `shared/{ui,charts,media,layout}` when a new shared primitive needs a home
  (no gate forces it today).

## 7. How to split a file

The same nine steps for every one of them. Steps 1–3 emit no JSX.

1. **Freeze.** Record `wc -l`, `npx tsc -b` and `npm run lint:budget` on the
   untouched file. Branch from a green tip; never start on a red file.
2. **Cut sheet.** List the seams before editing:
   `grep -nE '^(export )?(async )?function |^export const [A-Z]|^interface |^// ---' <file>`.
   Write `path:line → destination` in the change description. A file with no
   seam either keeps its size or gets a new one; do not invent a boundary.
3. **Pure first.** Move decision tables, parsers, geometry and defaults to
   `model/` (studio) or a camelCase `.ts` beside the primitive. Add one
   `.test.ts` per moved table. The shell keeps calling the same functions.
4. **Effects next.** Move each effect family to `hooks/use<Name>.ts` with its
   refs, abort controller and cleanup. One concern per hook; no effect is
   added, removed or reordered in a split.
5. **Parts.** One JSX region per file under `parts/`; a part receives only the
   props it renders; no part over 250 raw lines. Keep the presentational
   wrapper separate from the data hook.
6. **Shell.** Reduce to layout, selection and composition. Delete locals the
   parts and hooks now own. Target: shell < 600, module < 400, part < 250.
7. **Adopt.** Replace hand-rolled chrome with the shared primitives. If one is
   missing, stop and land it first; a split must not emit a new copy of a class
   string, backdrop or menu row.
8. **Types and constants last.** Move shapes to `model/types.ts` or
   `ui/src/types/`, tables to `constants.ts`. No new exported name may appear.
9. **Verify and report.** `npx tsc -b`, `npm test`, `lint:budget`,
   `check:boundaries`, and the duplication check on the touched
   folder; then quote before → after per new file and update §6. A visible
   change needs a screenshot.

Rules that keep it honest:

- **One file (or one concern) per change.** Never split and restyle, rename or
  re-localise together.
- **Move tests, never delete them.** A split that needs an assertion weakened
  is a behaviour change and is out of scope.
- **Stop at any step that is green.** Half a split is mergeable; a broken half
  is not.
- **A file with `export default` keeps it** until its own split; new files use
  named exports.
- **Line anchors above are raw counts.** Re-run the measurement; files move
  between passes, and an off-by-ten anchor is a bad cut.
- **A dirty file is someone's in-flight work.** If `git status` shows a
  modified file from the list above, re-measure rather than opening a second
  change against it.

## 8. Measuring

```bash
cd ui
# size and churn
find src -name '*.ts' -o -name '*.tsx' | wc -l
find src -name '*.ts' -o -name '*.tsx' | xargs cat | wc -l
find src -name '*.ts' -o -name '*.tsx' | grep -v test | xargs wc -l \
  | awk '$1>400 && $2!="total"' | wc -l

# lint findings by rule
npx eslint src -f json > /tmp/lint.json
node -e "const r=require('/tmp/lint.json');const c={};let e=0,w=0;for(const x of r)for(const m of x.messages){c[m.ruleId||'parse']=(c[m.ruleId||'parse']||0)+1;m.severity===2?e++:w++;}console.log({errors:e,warnings:w},c)"

# the ratchets
npm run check:index
npm run check:boundaries
npm run dead-code
```

`wc -l` counts raw lines; ESLint's `max-lines` excludes comments and blanks,
which is why the two numbers for the 400-line budget differ. Quote which one
you mean.

The duplication check is a hand pass: hash every six-line window (comments
dropped, literals skeletonised, brace-only lines ignored), then report windows
shared by two files and union the line numbers per file pair. The window is
deliberately short because this tree's duplication is block-shaped (a panel, a
tile grid, a menu row), not function-shaped; a token-clone detector
under-reports here, which is why there is none in CI.

## 9. Questions already settled

- **DOM tests**: `linkedom` + `react-dom/client` `createRoot` under `node --test`.
  The test glob is `src/**/*.test.ts`, so a rendered component is tested from a
  `.test.ts` file and a `.test.tsx` file would be silently skipped.
- **Vite asset imports under `node --test`**: a module that does
  `import url from './x.js?url'` answers with a dummy path, registered with
  `registerHooks` before the component import — the dynamic `await import()`
  that follows keeps the registration ahead of the module graph. Adding it once
  per test file is cheaper than a loader flag in the queue, which cannot reach
  the hook chain ahead of `tsx`'s own resolver.
- **No clone detector**: the hand-verified pairs
  above; `jscpd` would re-report those pairs and add semantic false positives
  for a dependency and CI runtime.
- **No global "≤ 10 files per folder" gate**: `check:boundaries` is the fence
  (no new cross-studio target) and folders shrink as their files are touched.
  A global target stays a direction, not a gate.
- **No React Compiler**: the lint set is clean and no measurement shows
  memoisation is the cost; enabling it would re-memoise code the explicit
  `useMemo`s made deliberate. Revisit only with a profiler trace.
- **Shapes**: UI-only types live in `ui/src/types/`, wire types are imported
  from `server/src/contracts/`; nothing is copied from the server.
- **`shells/tiers` is generated** from `ui-next/` and must not be edited
  (`src/shells/tiers/IMPORT.md`; `node scripts/import-tiers.mjs --check`).
  The genre taxonomy therefore has three sources but only two are editable
  (`data/genres.ts` and `shared/kit/MockLayouts.tsx`).
- **The `shared/kit` fork stays**: it is the skin contract, one behaviour body
  with two exports (`kit/` and `controls/`), not an accident. Its bodies were
  the tree's three verified clone pairs; the kit exports the same behaviour
  with a different look, and diverging the token layer instead would break the
  skins.

## 10. Type-safety pilots

Two TypeScript flags are on for one folder each, fenced by
`npm run check:index`:

- `noUncheckedIndexedAccess` on `src/utils` — 0 errors, down from 159 on
  2026-12-09, so the fence now catches a regression rather than working a wave
  down;
- `exactOptionalPropertyTypes` on `src/stores` — 0 errors, down from 42 on
  2026-12-09. The wave closed by declaring what the stores actually do: a queue
  entry, playback track, lyric queue row and post-process run clear a field by
  writing `undefined`, so those records now say `| undefined` on the fields they
  clear. The params snapshot got the same treatment in one named type,
  `GenerationParamsSnapshot` — the builder emits `undefined` for a knob the
  current backend or sampler does not have, and `Partial<GenerationParams>`
  cannot say that under the flag.

Neither is on for the app: `noUncheckedIndexedAccess` reports 680 errors
across `src/`, and `exactOptionalPropertyTypes` would surface every deliberate
`undefined` write in the app at once. A flag that ships hundreds of errors
is a flag nobody keeps green, so each pilot may only fall. Pure modules are
where an unchecked index is a maths bug, which is why `utils/` is first.
