# Frontend overlays

Decision record for how the UI draws panels over the page. Read this before
adding a `createPortal`, a backdrop, or a z-index.

## The decision

**Two primitives, one stacking scale — not one generic "overlay".**

| Kind | Primitive | What it is |
|---|---|---|
| Owns the screen | `components/shared/overlays/Modal.tsx` | Centre-screen dialog: backdrop, `role="dialog"`, focus trap, Escape, scroll containment |
| Anchored to a trigger | `components/shared/overlays/AnchoredPopover.tsx` | Portalled panel positioned against the element that opened it: outside-click, Escape, flip/clamp to the viewport |
| Page furniture | plain elements | The phone drawer scrim and the mobile param sheet are layout, not dialogs; they use `useSheetFocus` directly |

The two kinds were being written as one because both use `createPortal`, but
they differ in every behaviour that matters — a dialog traps focus and owns the
screen; a popover must not steal focus and must follow its trigger when the page
scrolls. A single primitive would have to be told which one it is on every call.

Behaviour is **not** re-implemented in the primitives. They compose what
`ui/src/hooks/` already provides: `useFocusTrap` (focuses the first control,
cycles Tab, consumes Escape, returns focus to the opener), `useEscapeKey`
(surfaces with no trap), `useSheetFocus` (focus/Escape/restore for a drawer or
sheet).

## Why

Measured on 2026-11-25 before the decision:

- **28 `createPortal` sites**: 19 full-screen dialogs, 6 trigger-anchored
  popovers (`{open && pos && createPortal(`), 2 inline panel overlays, 1 menu.
- **10 different backdrop class combinations** in those dialogs, across z-index
  values of `40`, `50`, `150`, `200` and `10000`.
- Each dialog carried its own Escape handler and its own focus handling; where it
  had none, Escape did nothing or leaked into the layer underneath.

The stacking order was therefore decided by whichever class string a component
happened to copy — the kind of bug that only shows up as "the wrong panel is on
top" on one screen.

## The scale

`ui/src/constants/zLayers.ts` names the values already in use:

```ts
Z.overChrome; // z-[60]    a sheet, banner or small form dialog: over app chrome
Z.drawer; // z-[140]   a side drawer
Z.modal; // z-[150]   a dialog that owns the screen
Z.modalTop; // z-[160]   a dialog over a dialog
Z.menu; // z-[9999]  a floating menu, tooltip or select list
Z.topModal; // z-[10000] a dialog that must clear a menu or tooltip
```

The module is the full list; these are the bands a new overlay picks from.

New code uses a token, never a literal. A new layer is placed _relative to these
names_; if it does not fit, extend the module (and this doc) rather than picking
a number inline. The exit criterion is that `z-[` appears in `zLayers.ts` only.

## Rules

1. **A dialog is a `Modal`.** It must have `onClose`, a `labelledBy` id that
   points at its heading (or `ariaLabel` when it has no heading element), and a
   `busy` flag when a command is in flight — while busy, Escape and the backdrop
   do nothing. Pass `closeOnBackdrop={false}` only when the content owns the
   backdrop press.
2. **The shell owns the frame** (backdrop, radius, border, padding, max height,
   scroll); the caller owns width and inner layout via `panelClassName`.
3. **Never add a backdrop class string.** If two dialogs need different chrome,
   that is a prop on `Modal`, not a copy of the markup.
4. **Do not stop propagation for Escape by hand.** `Modal` passes
   `consumeEscape: true`, so an Escape aimed at a dialog cannot also close the
   sheet beneath it.
5. **Portalled layers keep `data-portal-layer`.** `BarSection`'s dismiss handler
   reads it to tell "clicked inside the panel" from "clicked away" (#129/#126).
6. **A popover must not trap focus.** It closes on Escape and on outside click,
   and it keeps focus on its trigger unless its content is a form.

## Migration state

`MeasureMetadataDialog` is the reference: it uses `Modal` with no portal,
backdrop, `role="dialog"` section or Escape `onKeyDown` of its own.
`library/CoverArtPromptModal`, `training-studio/panels/FolderPicker`,
`NewDatasetWizard`, `BatchImportWizard`, `LyricSheetEditor`,
`player/LyricEditorModal`, `create/Yue2ScorePreviewModal`,
`library/ImportTracksModal`, `model-manager/ModelManagerModal` and
`shared/overlays/FileBrowserModal` are `Modal`s too; `LyricEditorModal` passes
`closeOnBackdrop={false}` and an `ariaLabel` because its editor owns the
backdrop press. `settings/UpdatesPanel` dropped the portal around
`ConfirmDialog`.

`HoverFullText`, `VramIndicator` (hover intent), `LyricEditorRepairPopover`
(height cap + captured Escape), `StyledSelect`, `global-bar/BackendToggle`
and `cover-studio/lyrics/SectionPlayback` are `AnchoredPopover`s. The
primitive's props are `right`/`left` placement, `capHeight`/`maxHeight`,
`escapeCapture`, `onPanelMouseEnter`/`onPanelMouseLeave`, `panelWidth`,
`inheritTint` and `surfaceClassName`.
`shared/controls/hoverCard/HoverCard.tsx` stays its own shape because a hover
card must clear every layer (`Z.aboveAll`). Plain `data-tooltip` hints use the
same `HoverCard` surface through the single
`shared/controls/hoverCard/TooltipHost.tsx` mounted in `main.tsx`; do not add a
second tooltip layer for a new component.

Remaining portals outside `shared/overlays/`:

- Page furniture and full-screen layers that stay direct portals:
  `player/FullScreenPlayer` (below), `sidebar/Sidebar`,
  `playlist/MobilePlaylistOverlay` and `settings/UpdateReconnectOverlay`.
- Menu shell that stays a direct portal: `shared/songs/songActions/menuChrome`
  owns the `role="menu"` panel, scrim and `Z.menu` placement, and renders a
  `BottomSheet` on phones.

`FullScreenPlayer` is a full-screen view, not a dialog: it pushes a history entry
so Android back closes it, closes on a downward swipe, and has no backdrop. `Modal`
would add a backdrop, a focus trap and an Escape path that fight the history entry,
so it keeps `role="dialog"` and `Z.modal` and is listed here only so the next
reader does not "fix" it.

## AnchoredPopover

`components/shared/overlays/AnchoredPopover.tsx`, with the placement maths in
`popoverPlacement.ts` so the flip and the clamp are tested without a DOM:

```tsx
<AnchoredPopover anchorRef={triggerRef} open={open} onClose={close}>
  {children}
</AnchoredPopover>
```

It owns: the portal, `Z.menu`, the position (measured in the ref callback, so the
panel's own height decides the side before the first paint), the flip above when
it does not fit below, clamping on both axes, outside-click via `useClickOutside`
(a press on the trigger counts as inside), Escape via `useEscapeKey`, and
reposition on scroll or resize. The optional props cover the cases that would
otherwise be a local copy: `capHeight` (cap to the room on the larger vertical
side, so long content scrolls inside) with `maxHeight` as its ceiling,
`escapeCapture` (consume Escape before the dialog below it),
`onPanelMouseEnter`/`onPanelMouseLeave` (hover intent), `panelWidth` (at least
this wide and at least the trigger's, right-aligned when wider), `inheritTint`
(carry the anchor's `data-tint` onto the portal) and `surfaceClassName` (a
caller's own surface family). It does **not** own focus, and by default it owns
the panel's surface: the shell supplies the background, border and shadow, the
caller the padding and width.

## Verifying an overlay change

- `npx tsc --noEmit -p tsconfig.app.json`
- `npx eslint <touched files>` — no new findings; the budget gate is the floor
- Keyboard pass: Tab cycles inside a `Modal` and never leaves it; Escape closes
  it and focus returns to the button that opened it; with a command running,
  Escape and the backdrop do nothing.
- A popover is looked at in Chromium, not only type-checked: `node
  scripts/ui-audit.mjs shots` (from `ui/`) writes one PNG per skin, theme and
  route from the stubbed preview server, and a throwaway CDP script can click a
  trigger and clip the screenshot to the panel. Reading the panel's
  `getBoundingClientRect` and computed style next to the picture catches a panel
  half a pixel off its trigger, which no assertion in the repo would.

## Asking before destroying something

Never call `window.confirm` or `window.prompt`. They render unthemed browser
modals, cannot show a destructive red action, and stall browser automation. Ask
through `confirmAction()` from `stores/confirmStore` and mount `ConfirmHost`
once.

Copy lives in `utils/confirmations` so the same action is worded the same way
everywhere: `confirmDeleteEntity`, `confirmDeleteMany`, `confirmDiscardChanges`,
`confirmOverwritePreset`, `confirmResetQueue`. Each names the thing, lists what
goes with it, and states that it is irreversible. Pass `title`/`message` to
supply translated copy; the English default is the fallback.

Call sites **chain rather than await** — `void confirmAction(...).then(ok => …)` —
which keeps every handler synchronous and its signature unchanged, so a
confirmation can be added without touching `useCallback` dependency arrays or
component props. Await only where the surrounding function is already async.

A dependency that needs to ask, such as `mirror.load`'s `confirm` hook, types it
`boolean | Promise<boolean>`: tests and native callers stay synchronous, the
shared dialog returns a promise.

`ConfirmDialog` renders its message with `whitespace-pre-line`, so a prompt that
lists files, sizes or checkpoints keeps its line breaks.

## Asking for a line of text

`askText()` is the prompt counterpart, from the same store; mount `PromptHost`
once beside `ConfirmHost`. It keeps `window.prompt`'s answer contract — a
string, or `null` when cancelled — renders through `Modal`, and refuses an
empty answer unless `allowEmpty` says clearing the value is meaningful. The
request carries `title`, optional `message`, `label`, `placeholder`,
`defaultValue` and `confirmLabel`; pass translated copy where the screen has it.
The two hosts answer a displaced request with its own cancel value, so a stale
dialog can never be confirmed by a later click.
