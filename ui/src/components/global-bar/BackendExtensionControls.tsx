// BackendExtensionControls.tsx — generic renderer for backend-declared knobs
//
// A backend without ACE's Lua plugin registry still has knobs, and it declares
// them as schema (capabilities().extensions) rather than as components. This
// renders that schema: one control per declared param, written straight into
// globalParams.backendParams under the param's own key.
//
// Split out of BackendGenerationDropdown when the knobs stopped belonging to a
// single cluster. Each param carries a `group`, and each dropdown asks for its
// own group — so a new knob lands in the right panel by declaring where it
// goes, with no UI change at all.

import React, { useState } from 'react';
import { ChevronDown } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useQuery } from '@tanstack/react-query';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { useCapabilities } from '@/hooks/useCapabilities';
import { Slider } from '@/components/shared/controls/Slider';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { backendModelsOptions, registryOptions } from '@/queries/global-models/options';
import type { BackendExtensionGroup, BackendExtensionParam } from '@/stores/backendStore';
import { readJson, writeJson } from '@/utils/storage/storageJson';

export const backendInputClasses =
  'w-full px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 ' +
  'text-sm text-zinc-800 dark:text-zinc-200 outline-none focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20';

/** The declared knobs belonging to one cluster. An untagged param is a
 *  'generation' param — that is where every knob lived before groups. */
export function useBackendExtensions(group: BackendExtensionGroup): BackendExtensionParam[] {
  const { capabilities } = useCapabilities();
  return (capabilities?.extensions ?? []).filter(p => (p.group ?? 'generation') === group);
}

type Accent = 'pink' | 'amber' | 'sky' | 'emerald' | 'purple' | 'teal' | 'cyan' | 'violet';

const YUE2_COMPOSER_SECTIONS = ['Planner (lead sheet)', 'Composer (song)', 'Lead sheet', 'Re-planning'];
const YUE2_COMPOSER_KEYS = ['yue2Cot', 'yue2MaxMinutes', 'yue2CfgScale', 'yue2CfgLyrics', 'yue2PreviewScore', 'yue2CaptionBpmKey'];

export const BackendExtensionControls: React.FC<{
  group: BackendExtensionGroup;
  /** Cluster accent, so a declared toggle matches the section it lives in
   *  (the same one BarSection is given in GlobalParamBar). */
  accentColor?: Accent;
  /** Keys to leave out, for a knob that does nothing in the current state. */
  hide?: string[];
}> = ({ group, accentColor = 'sky', hide }) => {
  const gp = useGlobalParamsStore(useShallow(s => ({
    backendParams: s.backendParams, setBackendParam: s.setBackendParam,
    flashCodesActive: s.flashCodesActive,
  })));
  const declared = useBackendExtensions(group);

  // `visible_when`, same schema field the Lua plugin renderer honours: a param
  // that only makes sense once another one is on (a name field under a save
  // toggle) declares its dependency rather than the UI hardcoding the pair.
  //
  // Compared as STRINGS because that is what the schema can carry — a declared
  // `equals: 'true'` has to match a real boolean `true` from backendParams.
  // The dependency is looked up across ALL extensions, not just this group's,
  // so a control can depend on one that renders in another cluster.
  const { capabilities } = useCapabilities();
  const flashLmControls = capabilities?.backend === 'flash' && group === 'lm';
  const { data: models } = useQuery({ ...backendModelsOptions('flash'), enabled: flashLmControls });
  const { data: registry } = useQuery({ ...registryOptions(), enabled: flashLmControls });
  const scoreDisabled = flashLmControls && registry?.files.some(file =>
    file.role === 'flash' && file.variant === 'lm' && file.noScore && file.filename === models?.defaults?.lm);
  const all = capabilities?.extensions ?? [];
  const valueOf = (key: string): unknown => {
    if (scoreDisabled && key === 'flashAbc') return false;
    const dep = all.find((d) => d.key === key);
    return gp.backendParams?.[key] ?? dep?.default;
  };
  const params = declared.filter((p) => {
    if (hide?.includes(p.key)) return false;
    const vw = p.visible_when;
    if (!vw) return true;
    if (vw.greater_than !== undefined) return Number(valueOf(vw.key)) > vw.greater_than;
    if (vw.less_than !== undefined) return Number(valueOf(vw.key)) < vw.less_than;
    const cur = String(valueOf(vw.key) ?? '');
    if (vw.not_equals !== undefined) return Number(cur) !== Number(vw.not_equals) && cur !== vw.not_equals;
    return cur === vw.equals;
  });

  // YuE2 rendering a Flash song's codes samples nothing: the composer's knobs are inert.
  const codesOff = (p: BackendExtensionParam) => capabilities?.backend === 'yue2' && gp.flashCodesActive
    && (YUE2_COMPOSER_SECTIONS.includes(p.section ?? '') || YUE2_COMPOSER_KEYS.includes(p.key));
  const renderParam = (p: BackendExtensionParam): React.ReactNode => !codesOff(p) ? renderControl(p) : (
    <fieldset key={p.key} disabled className="opacity-40" title="Not used: YuE2 is rendering a Flash song's codes">
      {renderControl(p)}
    </fieldset>
  );

  const renderControl = (p: BackendExtensionParam): React.ReactNode => {
        const locked = !!scoreDisabled && p.key === 'flashAbc';
        const value = locked ? false : gp.backendParams?.[p.key] ?? p.default;
        // Icon only while the value has moved from the schema default, and
        // only for params that declare one — an undeclared default has
        // nothing to reset to.
        const showReset = !locked && p.default !== undefined && value !== p.default;
        const resetParam = () => gp.setBackendParam?.(p.key, p.default);
        if (capabilities?.backend === 'flash' && p.key === 'flashSteps' && Number(value) === 0) {
          const solver = all.find(d => d.key === 'flashSampler');
          const selected = gp.backendParams?.flashSampler ?? solver?.default;
          const option = solver?.options?.find(o => o.value === selected) as { default_steps?: number } | undefined;
          return (
            <div key={p.key}>
              <div className="flex items-center justify-between min-h-6 mb-1.5">
                <ParamLabel label={p.label} info={p.hint} className="text-xs font-medium text-zinc-500 uppercase tracking-wider" />
                <span className="text-xs text-zinc-600 dark:text-zinc-400 font-mono">{option?.default_steps ?? '—'} (default)</span>
              </div>
              <input type="range" value={0} min={p.min ?? 0} max={p.max ?? 100} step={p.step ?? 1}
                aria-label={p.label} onChange={e => gp.setBackendParam?.(p.key, Number(e.target.value))} className="w-full" />
            </div>
          );
        }
        if (p.type === 'slider') {
          return (
            <div key={p.key}>
              <Slider
                label={p.label}
                info={p.hint}
                value={typeof value === 'number' ? value : Number(p.default ?? 0)}
                onChange={(v: number) => gp.setBackendParam?.(p.key, v)}
                min={p.min ?? 0}
                max={p.max ?? 1}
                step={p.step ?? 0.1}
                defaultValue={typeof p.default === 'number' ? p.default : undefined}
              />
            </div>
          );
        }
        if (p.type === 'toggle') {
          // The app's toggle, not a raw checkbox — and the hint is reachable
          // the way every other param type's is. A declared toggle used to
          // render neither, so knobs like Low-Step Compensation and Play While
          // Rendering shipped their whole explanation to nobody.
          return (
            <div key={p.key} className="flex items-start justify-between gap-3">
              <div className="flex-1 min-w-0">
                <ParamLabel label={p.label} info={locked ? 'The selected Flash LM skips ABC score writing.' : p.hint}
                  className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
                  onReset={showReset ? resetParam : undefined} />
              </div>
              <div className="pt-0.5">
                <Toggle
                  size="sm"
                  checked={!!value}
                  disabled={locked}
                  aria-label={p.label}
                  onChange={(on) => gp.setBackendParam?.(p.key, on)}
                  accent={accentColor}
                />
              </div>
            </div>
          );
        }
        if (p.type === 'select') {
          return (
            <div key={p.key}>
              <ParamLabel label={p.label} info={p.hint} rootClassName="flex mb-1.5"
                className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
                onReset={showReset ? resetParam : undefined} />
              <StyledSelect
                accent={accentColor}
                className="w-full"
                value={String(value ?? '')}
                onChange={(v) => gp.setBackendParam?.(p.key, v)}
                options={(p.options ?? []).map((o) => ({ value: o.value, label: o.label }))}
              />
            </div>
          );
        }
        if (p.multiline) {
          // A dropped text file (an .abc lead sheet exported from MuseScore,
          // say) replaces the contents, so nobody has to open it and paste.
          return (
            <div key={p.key}>
              <ParamLabel label={p.label} info={p.hint} rootClassName="flex mb-1.5"
                className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
                onReset={showReset ? resetParam : undefined} />
              <textarea
                className={`${backendInputClasses} font-mono text-xs min-h-[6rem] resize-y`}
                spellCheck={false}
                value={String(value ?? '')}
                onChange={(e) => gp.setBackendParam?.(p.key, e.target.value)}
                onDragOver={(e) => { if (e.dataTransfer.types.includes('Files')) e.preventDefault(); }}
                onDrop={(e) => {
                  const file = e.dataTransfer.files[0];
                  if (!file) return;
                  e.preventDefault();
                  void file.text().then((text) => gp.setBackendParam?.(p.key, text));
                }}
              />
            </div>
          );
        }
        return (
          <div key={p.key}>
            <ParamLabel label={p.label} info={p.hint} rootClassName="flex mb-1.5"
              className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
              onReset={showReset ? resetParam : undefined} />
            <input
              className={backendInputClasses}
              value={String(value ?? '')}
              onChange={(e) => gp.setBackendParam?.(p.key, e.target.value)}
            />
          </div>
        );
  };

  // Sections (`section` on the schema): knobs without one render flat; the
  // rest fold under one collapsible header per section, collapsed by default
  // so a backend with many knobs shows a couple of headers rather than the
  // whole list. A section renders where its first knob is declared, so a
  // solver's params fold up right under the solver picker. The header counts
  // how many of its knobs sit off their default, so a folded section still
  // says whether it is doing anything.
  const items: (BackendExtensionParam | string)[] = [];
  for (const p of params) {
    if (!p.section) items.push(p);
    else if (!items.includes(p.section)) items.push(p.section);
  }
  // Open/closed state survives reloads (per backend + cluster + section).
  const backendId = capabilities?.backend ?? 'backend';
  const storageKey = `hs-ext-sections:${backendId}:${group}`;
  const [open, setOpenState] = useState<Record<string, boolean>>(() => {
    return readJson<Record<string, boolean>>(storageKey, {});
  });
  const setOpen = (next: Record<string, boolean>) => {
    setOpenState(next);
    writeJson(storageKey, next);
  };
  const hintOf = (name: string) => params.find((p) => p.section === name && p.section_hint)?.section_hint;
  const changedIn = (name: string) => params.filter((p) => p.section === name && (() => {
    const v = gp.backendParams?.[p.key];
    return !(v === undefined || v === null || v === '' || v === p.default);
  })()).length;

  return (
    <>
      {items.map((name) => {
        if (typeof name !== 'string') return renderParam(name);
        const isOpen = !!open[name];
        const changed = changedIn(name);
        return (
          <div key={name} className="rounded-xl border border-white/10 bg-white/[0.03] overflow-hidden">
            <button
              type="button"
              onClick={() => setOpen({ ...open, [name]: !isOpen })}
              className="w-full flex items-center justify-between px-3 py-2 hover:bg-white/5 transition-colors"
            >
              <div className="flex items-center gap-2">
                <ChevronDown size={12} className={`text-zinc-400 transition-transform duration-200 ${isOpen ? 'rotate-180' : ''}`} />
                <div onClick={(e) => e.stopPropagation()}>
                  <ParamLabel label={name} underline={false} info={hintOf(name)}
                    className="text-[10px] font-semibold text-zinc-400 uppercase tracking-wider" />
                </div>
              </div>
              <span className="text-[10px] text-zinc-500 font-mono">{changed ? `${changed} changed` : 'default'}</span>
            </button>
            {isOpen && (
              <div className="px-3 pb-3 space-y-3">
                {params.filter((p) => p.section === name).map(renderParam)}
              </div>
            )}
          </div>
        );
      })}
    </>
  );
};

/** Compact "Label: value" list for a cluster's badge. Only knobs that are
 *  actually set are worth the width, so a param sitting on its declared
 *  default is skipped — a badge that always reads the same tells you nothing. */
export const useBackendExtensionSummary = (group: BackendExtensionGroup, hide: string[] = []): string[] => {
  const gp = useGlobalParamsStore(useShallow(s => ({
    backendParams: s.backendParams, setBackendParam: s.setBackendParam,
  })));
  const params = useBackendExtensions(group);
  const parts: string[] = [];
  for (const p of params) {
    if (hide.includes(p.key)) continue;
    const v = gp.backendParams?.[p.key];
    if (v === undefined || v === null || v === '' || v === p.default) continue;
    parts.push(`${p.label}: ${typeof v === 'boolean' ? (v ? 'on' : 'off') : v}`);
  }
  return parts;
};
