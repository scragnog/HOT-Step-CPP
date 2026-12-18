# TanStack Query — architecture, status, and worklist

`@tanstack/react-query` ^5.104.3, audited against `ui/` on 2026-10-27; guards,
counts and invalidation owner re-checked 2026-12-15 (§Verification). Decision record
and operational reference: what shipped, the rules, the layer map, the
sanctioned exceptions, the audit method.

Companion documents (they own the detail this page does not repeat):

- [ui-server-state.md](ui-server-state.md) — policy contract: server vs client
  state, key schema, consumer manifest.
- [architecture.md — UI server state](architecture.md#ui-server-state) — short
  system-level summary and area map.

## Status

Each phase is the work that resolved one of the original audit findings (F1–F5,
last column). F4 keeps its numbered anti-pattern ledger: #1–#13 closed, #14–#17
in the sanctioned table below.

| Workstream | Scope | Findings | Outcome |
|---|---|---|---|
| **P1** — deprecation sweep | `fetchQuery` → `queryClient.query()`; ESLint guard | F1 | **Done.** Zero non-test `fetchQuery` |
| **P2** — transport + writes | One axios transport, one error notifier, `writeAndInvalidate` / `useUpload`, one invalidation owner | F2, F5 | **Done.** SSE stays on fetch; one interceptor with GET silent and status-mapped copy; `invalidateQueries` is ESLint-guarded |
| **P3** — component mutations | `useMutation` at named write sites; double-toast sweep | F2 | **Done.** Component writes converted; store writes on `writeAndInvalidate`; `runCommand` → `trainingWritePlan`. Long-lived job/stream flows stay imperative by design |
| **P3.1** — mutation consistency | Legacy studio CRUD handlers | F2 | **Done.** Lyric Studio CRUD, prompts, presets and song deletes converted |
| **P4** — reads and timers | Storm poll/control, disco wait, VST poll, scans | F3 | **Done.** Uploads on `useUpload`; polls on `refetchInterval`/`pollWhile`; disco on `waitForQuery`; scans/previews converted. No component-owned network interval remains outside the health probe and the fixed-cadence exceptions recorded below |
| **P5** — env form | `useEnvSettingsForm` over `useQuery` | — | **Done.** Draft/seed/save lifecycle + draft-safety tests |
| **P6** — composers and dedup | One factory per entity, duplicate factories removed | F4 | **Done.** F4 #1–#13 closed; #14–#17 sanctioned |
| **P7** — structural | Training SSE second owner, audio-queue executor state | F3 remainder | **Done.** 7.2 (queue projection) and 7.1(a–d) (one job cache, one bridge owning the job stream, store keeps only the selected id) shipped |

## Architecture

```
[ UI components ]      consume query state, trigger mutations
       ↕
[ TanStack Query ]     cache, dedup, retry, isPending/isError
       ↕                queryManager is the only invalidation owner
[ Axios transport ]    one instance; auth + global error interceptors
       ↕
[ REST API ]           SSE is a separate push channel into the cache
```

The module-by-module map is the [layer map](#layer-map) below. The key schema,
key rules and shared-key table live in [ui-server-state.md#keys](ui-server-state.md#keys);
the table below is the part that changes when a new resource class appears.

## Layer map

### Foundation

| File | Role |
|---|---|
| `client.ts` | One HMR-stable `QueryClient`: `staleTime` 30 s, `gcTime` 5 min, focus refetch off, reconnect refetch on, retry ≤ 2 for network/5xx, mutations never retried. Mounted once in `main.tsx`. |
| `contract.ts` | Retry predicate, abort detection, `pollWhile()` (1.5 s active, doubling to 30 s while failing). |
| `keys.ts` | Five-slot key schema `['hs', resource, scope, id, filters]`, `serverKey`/`resourceKey`/`scopeOf`, auth session epoch, shared keys. |
| `invalidation.ts` | The **only** file allowed to call `invalidateQueries`; exposes `queryManager` groups, the event map and `invalidateEvents`. |
| `writes.ts` | `writeAndInvalidate(client, fn, plan)` for non-React stores, plus `useUpload()`. |
| `sseBridge.ts` | SSE frames → coalesced invalidations, in-place `setQueryData` updates, `once` ledger, optional per-frame callbacks. |
| `wait.ts` | `waitForSnapshot` / `waitForQuery` — the non-React `QueryObserver` waiter: canonical keys, `pollWhile`, auth-epoch guard, duplicate suppression (`deliverRepeats` opts back in). |
| `workflowFollow.ts` | `followWorkflowJob` — the one job-follow implementation: abort plumbing, auth-epoch guard, 50 ms coalesced invalidation. |
| `client.ts` + `keys.ts` + `AuthContext.ts` | A session-epoch change cancels and drops every auth-scoped query from the previous token. |

### Resource slices

| Area | Covers |
|---|---|
| `shell-queue/` | App shell, library, songs, queue, settings, lyrics sidecars, preferences, file browse |
| `global-models/` | Models, adapters, plugins, VRAM, backends, capabilities, presets |
| `studios/` | Extraction, separation, workflow, song-builder, inspire/assistant, MIDI |
| `cover-lyrics/` | Lyric Studio (lireek), cover workflows, sidecar snapshots |
| `training-data/` | Datasets, samples, preparation, training reads |
| `training-runs/` | Jobs, review, scores, ladder, workers, status polls, run SSE |
| `compare/` | Compare sessions, take analysis, diff trace, library search |

## The pattern by entity type

The same shape is used for every resource class:

| Entity type | Pattern | Examples |
|---|---|---|
| Collection + detail | One factory each; detail key carries the id | `songsOptions`/`songOptions`, `trainingQueries.datasets`/`dataset`, `runQueries.mm3Runs` |
| Singleton / snapshot | One factory, no id | `envOptions`, `pluginsOptions`, `healthOptions`, `trainingQueries.capabilities` |
| Job / status | Factory + `pollWhile`, `staleTime: 0` | `trainingQueries.job`, `runQueries.workerUpdate`, `postProcessStatusOptions`, `sa3PreviewOptions` |
| Form-seeding read | `query()` with `staleTime: 0`, never observed | `readSong`, `readAudioQueue`, `trainingQueries.sampleYue2`, `readSnapshot` |
| Cross-area resource | `SHARED` name + `sharedKeys`; the owner exports the factory, other areas re-export or call it | `sharedKeys.songs`, `sharedKeys.workflowJob`, `gpusOptions`, `browseOptions` |
| Store / service read | Imperative `query()` through the area's `read*` helper | `shell-queue/queue.ts`, `preferences.ts`, `cover-lyrics/reads.ts` |
| Write in React | One `useMutation`; `onSuccess` invalidates via `queryManager` | Component writes, `useEnvSettingsForm`, `useReferenceTracks` |
| Write outside React | `writeAndInvalidate(client, fn, plan)` | `trainingStore`, queue/store commands |
| Stream-backed | `bridgeEvents` / `followWorkflowJob` map frames to the cache | downloads, workflows, training run events |

**Key naming.** `training-data` declares its names once in `TD`, `training-runs`
in `TR`; shell-queue, global-models and studios export one named factory per
resource; cover-lyrics uses `snapshotOptions(domain, path)` for the generic
wire-snapshot case, sa3-previews keeps `sa3PreviewKeys`. All produce the same
five-slot key, and every factory returns `queryOptions(...)` (a few compose one
with a spread for a per-resource override). `Worker` is defined once in `keys.ts`
and shared by both training areas.

## Conventions

1. **Reads:** declare an options factory in the owning area; consume it with
   `useQuery({ ...options, enabled })`. Never hand-build a key or `queryFn` in a
   component.
2. **Writes in React:** one `useMutation` per command, invalidating in
   `onSuccess` through `queryManager`. Use `silent: true` only when the
   component owns the error display.
3. **Writes outside React:** `writeAndInvalidate(client, fn, plan)`; the plan
   is mandatory.
4. **Invalidation:** never call `invalidateQueries` outside
   `queries/invalidation.ts`; add a `queryManager` group instead. Enforced by
   `ui/eslint.config.js` (`noDirectInvalidate`, tests exempt) and probe-tested:
   the rule fails on a call elsewhere, so a skin write cannot become a second
   owner (`skin-api/savedRecords.ts` writes through `queryManager.seeds.list` /
   `profiles.backend`).
5. **Polling:** use `refetchInterval` / `pollWhile` or `waitFor*`. Do not add
   fetching `setInterval`s. A fixed cadence is acceptable only when a missed
   tick is worthless — record it below.
6. **Errors:** see [Errors](#errors).
7. **Keys:** to move an entry to a new id/scope, add a composer in `keys.ts`;
   never splice a tuple by index.
8. **Optimistic updates:** snapshot in `onMutate`, restore in `onError`.
9. **One-shot form reads:** a read that only seeds a form or wizard uses
   `queryClient.query()` with `staleTime: 0` and is never observed.
10. **Imperative orchestration:** long-lived job and stream flows stay outside
    React with their own request and progress state. Training commands
    invalidate through `trainingWritePlan`.
11. **Deletes:** cancel the old reads before the command and again after
    success, then remove the accepted rows.
12. **Hooks:** factory-in-component is the default. A named hook exists only
    when the query lifecycle or derived state is shared (`useRunJob`,
    `useJobSelection`, `useReferenceTracks`, `useVram`), or the hook owns
    non-query work (`useDownloadStream`, `useCaptionFile`,
    `useEnvSettingsForm`). Single-consumer wrappers may sit next to their
    component; move them into `queries/<area>/` when a second consumer appears.

### Sanctioned exceptions (change the doc before “fixing” one)

| Exception | Why it stays |
|---|---|
| SSE streams (`sharedEventSource.ts`, `useEventSource.ts`, `bridgeEvents`) | Axios cannot stream response bodies; the bridge fills the same cache entries. |
| Media blobs and peaks (`StemMixer`, `useAbEngine`, `useStreamAudio`, `audio/peaksClient`) | Binary playback, not JSON server state. |
| `/api/health` probes (`App.tsx`) | Liveness transport that may reload the page; it must not pollute the cache. |
| Sidecar text reads (`utils/lyrics/lrcUtils.ts`, `utils/lyrics/wordLrcUtils.ts`, `LyricsBar`, `SectionMarkers`) | Text payloads outside the JSON transport, keyed through `sharedKeys`; absent and failed both mean "no lyrics". |
| Queryable POST (`yue2CoverApi.ts`, `cover-lyrics/cover` for `/source-metadata` and `/sections/review`) | Read-only and idempotent; `filters` carry only answer-changing fields (`songId`/`sourceAudioUrl`, `abc`/`lyrics`), never hints such as `sourceLabel` or `force`. |
| `useDownloadStream` disabled observer (`components/model-manager/useDownloadStream.ts`, `global-models/downloads`) | Deliberate SSE cache slot: the download bridge replaces the whole entry with each validated frame, so there is no snapshot to fetch. |
| `waitForSnapshot` / `waitForQuery` | Services and stores cannot use hooks; the observer reuses the same cache and polling policy. |
| Fixed-cadence `refetchInterval` (Directed Drift 2 s, VST GUI 1.5 s) | A missed tick is replaced by the next one, so `pollWhile` backoff only adds latency. |
| `Sa3TrainCard` local status factory | F4#17 until SA3 moves into `training-data`. |
| `Yue2CoverDrift`, `useCoverArtGeneration` follow-up | The result is module state or a `cover-art-updated` event, not a cache read. |
| `BackendToggle.tsx:31`, `MonitorBar.tsx:43` side-effect observers | The observer keeps the entry fetched and the monitor polled; the store projection (`backendStore`, `vstChainStore`) owns the visible state. |
| `NoModelsBanner` | Derived banner; an error must not claim "no models". |
| `SettingsPanel` health/worker reads | Ancillary status; the env hook renders its own line. |

### Errors

The axios interceptor is the only failure notifier: GETs never toast (reads
render `isError` / `QueryError`), aborts never surface, and a command passes
`silent: true` when it renders its own failure line. Status mapping: no response →
unreachable, one deduped warn on 401, translated `api.error.*` for 403/404/5xx,
otherwise the server's `error` field. Uploads stay on XHR for progress but route
failures through the same handler; their timeout is a silence watchdog, not
`xhr.timeout`.

## Status

All phases are closed. The `queryClient.query()` inventory is 30 sites in 18
non-test files (§Verification); one key has one fetch owner. The per-site
verdicts are in [the P8 appendix](#appendix-p8-reactive-read-migration).

Compare has its own stable `queries/compare/` slice (read factories,
mutations with optimistic scoring and rollback, list-membership invalidation);
`analysis`/`diff` keep five-minute freshness because they are expensive and
cached server-side, and song search keeps the previous page while the next one
loads.

**P7 notes:** the job cache, stream ownership and audio-queue cadence live in
`queries/training-runs/` and `queries/shell-queue/projection.ts`. Two chart
readers (`Yue2SplitChart`, `cards/aitk/useAitkChart.ts`) keep a metric-only
subscription and never write the job cache. `cancelJob` writes `cancelled`
itself because the server can close the stream before its terminal frame lands.

**Watch:** MM3 and YuE2 status routes share the frame vocabulary. A job stream
that 404s after a server restart is synthesized as failed by the bridge's error
probe (only on confirmed 404; transient errors leave the cached state for the
poll to recover). Once a job reaches terminal status the SSE bridge tears down
so the EventSource does not reconnect and replay forever.

## Verification

Guard greps, from `ui/` — each prints only the exception it names:

```sh
grep -rn "fetchQuery" src --include=*.ts --include=*.tsx | grep -v '\.test\.'         # empty
grep -rn "invalidateQueries" src --include=*.ts --include=*.tsx | grep -v '\.test\.'  # queries/invalidation.ts + its own comment
grep -rn "queryKey: \[" src/components --include=*.ts --include=*.tsx              # empty: keys come from factories
# …and the rule that makes the grep unnecessary for a new site:
npm run lint:budget                                        # no noDirectInvalidate hit
grep -rn "new FormData(" src/services --include=*.ts                                  # httpClient.upload only
grep -rn "fetch(" src/services --include=*.ts                                         # transport internals + SSE only
```

Imperative reads in components are blocked by ESLint, not a grep: `npx eslint
src` must report no `no-restricted-syntax` hits from the component rule, and the
exemption list in `ui/eslint.config.js` is the audited set (re-audited
2026-12-09: deleting every entry brings back 20 component-read errors in eight of
the nine files, so each is still doing work; on 2026-12-15 the joint card's
entry split into `cards/aitk/useAitkJobs.ts`, `useAitkPrepare.ts` and
`useAitkRun.ts`, which makes eleven entries).

Inventory for the layer map and the [P8 appendix](#appendix-p8-reactive-read-migration):

```sh
grep -rn "useQuery(" src --include=*.ts --include=*.tsx | grep -v '\.test\.' | wc -l
grep -rn "useMutation(" src --include=*.ts --include=*.tsx | grep -v '\.test\.' | wc -l
grep -rn "\.query(" src --include=*.ts --include=*.tsx | grep -v '\.test\.'
```

Re-run them after a structural change and update this block in the same commit.

**Current:** `tsc -b` clean; `eslint` **0 errors, 0 warnings**;
UI suite **151/151 files**; `queryClient.query()` on
**30 lines in 18 files**; the `useQuery`/`useMutation` totals are the greps above.
`react-hooks/set-state-in-effect` is an `error` again, and the 400-line allowlist
holds only the files that still fail it.

## Appendix: P8 reactive read migration

**Status:** closed. P8.0–P8.4 landed through 2026-12-15. The goal was a
component render path that owns a read imperatively; none remains.

`queryClient.query()` is now **30 sites in 18 non-test files** (§Verification).
The 45 sites measured on 2026-10-28 split five ways: 3 component reads to
observe (P8.2), 3 deferred (P8.4), 4 duplicate or dead (P8.1), 7 Training Studio
store snapshots (P8.3), and 28 sanctioned non-React flows. The non-React
`client.query(...)` calls in component handlers and effects (22 at measurement)
were never render-path reads. `InstaGenPanel.tsx` also had a component read, but
it enters through `instaWorkflowApi.getDocument`, so it is not in the count.

### Kept by design

- **`BatchImportWizard.tsx:166`** (root listing, handler): a command path. Picking
  a folder seeds `rows` and drives the scan loop; re-picking the same root must
  re-read and re-scan. The row scan stays sequential; 20 folders must not open 20
  concurrent recursive reads (`useQueries` only).
- **`InstaGenPanel` recovery read:** mount-time one-shot that initialises five
  panel states; not in the count.
- **Dataset detail (P8.3 step 4b):** `trainingQueries.dataset(worker, id)` has
  one reader, `openDataset`, and its `samples` seed the SSE-merged maps that ten
  panels read synchronously. Observing it needs a sample-ownership redesign.
  No component observes the key; the store projection stays by design.
- **`queries/studios/recordings.ts:102`:** fallback status read in the area
  slice's list builder; a hook would trade a sequential build for `useQueries`.
- **`ProviderSelector.getCachedProviders` (`providerSelectorModel.ts:29`):**
  forced refresh used by the selectors; `ensureQueryData` would return cached
  data, so `queryClient.query({ ...options, staleTime: 0 })` is correct.
- **Deleted duplicates (P8.1):** `loadPipelines`, `loadYue2Batches`, the monitor
  poll and the plugin scan read. **P8.3 step 5:** `trainLmStatus` and
  `trainDitStatus` store copies are gone; `plugins/ace.tsx` observes both
  factories. `backendStore` warm-ups, `vstChainStore.loadChain` and the training
  job probe stay in the sanctioned table with their reasons.

### Sanctioned flows

These keep their imperative read: none is a component render path. The three
handlers are pinned by an audited ESLint exemption entry (`ui/eslint.config.js`).

- Binary and text payloads (2): `audio/peaksClient.ts:58`,
  `utils/lyrics/yue2CaptionSource.ts:219`.
- Query-slice and service reads (16): `queries/studios/workflows.ts:13,14`,
  `queries/studios/recordings.ts:102`, `queries/cover-lyrics/reads.ts:55`,
  `queries/cover-lyrics/workflows.ts:35,37`,
  `queries/shell-queue/queue.ts:124,129,132,136`,
  `queries/shell-queue/preferences.ts:52,70`,
  `queries/global-models/presets.ts:35`, `services/yue2CoverApi.ts:224`,
  `services/supersepApi.ts:133`, `services/stemStudioApi.ts:203`.
- Store flows (9): `stores/backendStore.ts:110,131,141`,
  `stores/vstChainStore.ts:179`, `stores/training/runtime.ts:119,186,190`,
  `stores/training/datasets.ts:119,149`.
- Handlers (3): `components/lyric-studio/write/providerSelectorModel.ts:29`,
  `components/training-studio/datasets/BatchImportWizard.tsx:112,166`.
