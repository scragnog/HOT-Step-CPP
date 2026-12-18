import { MulacoverPackNotice } from '@/components/cover-studio/mm3/HeartmulaCoverPanel';
// ModelCatalogueTab.tsx — Tabbed model catalogue browser
//
// Two-level tabs: a top-level family bar (ACE-Step 1.5 / MiniMax-Music3 /
// YuE2 / Shared) selects which backend's models to browse, and — for
// families with more than one role — a role sub-tab bar underneath picks
// the specific component (DiT, LM, VAE, ...). The family selection is
// controlled by the parent (ModelManagerModal) so the Starter Packs section
// above the catalogue can filter to the same family.
//
// The tables and the groupings are in `catalogue/grouping.ts`, and the three
// families that need their own layout — YuE2's quant ladder, the StableStep
// licence gate, MM3's TensorRT builders — are their own components under
// `catalogue/`. What is left here is the tab bar and which section each tab
// shows.

import React, { useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ModelRow } from './ModelRow';
import type { RegistryFile } from '@/types';
import type { FamilyTab, RoleTab } from './modelFamilies';
import {
  FAMILY_SECTIONS,
  ROLE_INFO,
  activeJobFor,
  groupDitFiles,
  groupLmFiles,
  type CatalogueRowActions,
} from './catalogue/grouping';
import { CollapsibleGroup } from './catalogue/CollapsibleGroup';
import { Yue2Tab } from './catalogue/Yue2Tab';
import { StableStepTab } from './catalogue/StableStepTab';
import { Mm3TrtGroup } from './catalogue/Mm3TrtGroup';

interface Props extends CatalogueRowActions {
  files: RegistryFile[];
  /** Selected by the family tab bar in ModelManagerModal (which also filters
   *  the Starter Packs section to the same family) — the sole reason this
   *  is a prop rather than local state. */
  activeFamily: FamilyTab;
}

export const ModelCatalogueTab: React.FC<Props> = ({
  files,
  downloadJobs,
  onDownload,
  onCancel,
  onResume,
  onDelete,
  activeFamily,
}) => {
  const { t } = useTranslation();
  const sections = FAMILY_SECTIONS[activeFamily];
  const [activeSection, setActiveSection] = useState<RoleTab>(sections[0].id);

  // Switching family can leave activeSection pointing at a section that
  // doesn't exist under the new family — snap back to that family's first.
  const [familySeen, setFamilySeen] = useState(activeFamily);
  if (familySeen !== activeFamily) {
    setFamilySeen(activeFamily);
    if (!sections.some((s) => s.id === activeSection)) setActiveSection(sections[0].id);
  }

  const rowProps: CatalogueRowActions = { downloadJobs, onDownload, onCancel, onResume, onDelete };

  const ditGroups = useMemo(() => groupDitFiles(files), [files]);
  const lmGroups = useMemo(() => groupLmFiles(files), [files]);
  const byRole = useMemo(() => {
    const map = new Map<RoleTab, RegistryFile[]>();
    for (const f of files) {
      const list = map.get(f.role as RoleTab) ?? [];
      list.push(f);
      map.set(f.role as RoleTab, list);
    }
    return map;
  }, [files]);
  const roleFiles = (role: RoleTab) => byRole.get(role) ?? [];
  // The TensorRT ONNX graph is role 'mm3' (it lives in models/mm3/ like every
  // other MM3 weight) but renders in its own group below, not the flat list —
  // split it out here rather than filtering inline at every use site.
  const mm3Files = useMemo(
    () => files.filter((f) => f.role === 'mm3' && f.id !== 'mm3-dit-trt-onnx'),
    [files],
  );
  const mm3TrtOnnx = useMemo(() => files.find((f) => f.id === 'mm3-dit-trt-onnx'), [files]);
  const mm3TrtCore = useMemo(
    () => files.filter((f) => f.id === 'trt-rt-nvinfer' || f.id === 'trt-rt-onnxparser'),
    [files],
  );
  const mm3TrtBuilders = useMemo(
    () => files.filter((f) => f.role === 'runtime' && f.id.startsWith('trt-rt-builder-')),
    [files],
  );

  const renderSimpleGroup = (roleFileList: RegistryFile[], info?: string) => (
    <div className="space-y-3">
      {info && (
        <div className="rounded-xl bg-zinc-100/50 dark:bg-zinc-800/50 border border-zinc-200 dark:border-white/5 px-4 py-3 text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
          {info}
        </div>
      )}
      <div className="space-y-1.5">
        {roleFileList.map((f) => (
          <ModelRow
            key={f.id}
            file={f}
            downloadJob={activeJobFor(downloadJobs, f.id)}
            onDownload={onDownload}
            onCancel={onCancel}
            onResume={onResume}
            onDelete={onDelete}
          />
        ))}
      </div>
    </div>
  );

  return (
    <div>
      {/* Role sub-tab bar — only when the family has more than one section.
          (The family tab bar itself lives in ModelManagerModal, which also
          uses it to filter the Starter Packs section above this component.) */}
      {sections.length > 1 && (
        <div className="flex gap-1 border-b border-zinc-200 dark:border-white/5 mb-4 overflow-x-auto">
          {sections.map((tab) => {
            const inSection = roleFiles(tab.id);
            const installedCount = inSection.filter((f) => f.installed).length;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveSection(tab.id)}
                className={`px-4 py-2.5 text-xs font-medium whitespace-nowrap transition-colors border-b-2 -mb-px ${
                  activeSection === tab.id
                    ? 'text-pink-400 border-pink-500'
                    : 'text-zinc-500 border-transparent hover:text-zinc-700 dark:hover:text-zinc-300'
                }`}
              >
                {tab.label}
                <span className="ml-1.5 text-[10px] text-zinc-600 font-mono">
                  {installedCount}/{inSection.length}
                </span>
              </button>
            );
          })}
        </div>
      )}

      <div className={sections.length === 1 ? 'mt-4' : ''}>
        {activeSection === 'dit' && (
          <div className="space-y-3">
            {ditGroups.map((g) => (
              <CollapsibleGroup key={g.name} group={g} {...rowProps} />
            ))}
          </div>
        )}

        {activeSection === 'lm' && (
          <div className="space-y-3">
            <div className="rounded-xl bg-zinc-100/50 dark:bg-zinc-800/50 border border-zinc-200 dark:border-white/5 px-4 py-3 text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
              {ROLE_INFO.lm}
            </div>
            {lmGroups.map((g) => (
              <CollapsibleGroup key={g.name} group={g} {...rowProps} defaultOpen />
            ))}
          </div>
        )}

        {activeSection === 'embedding' &&
          renderSimpleGroup(roleFiles('embedding'), ROLE_INFO.embedding)}
        {activeSection === 'vae' && renderSimpleGroup(roleFiles('vae'), ROLE_INFO.vae)}
        {activeSection === 'pp-vae' && renderSimpleGroup(roleFiles('pp-vae'), ROLE_INFO['pp-vae'])}
        {activeSection === 'heartmula' && (
          <div className="space-y-3">
            <MulacoverPackNotice />
            {renderSimpleGroup(
              roleFiles('heartmula'),
              t(
                'models.heartmula.info',
                'Choose matching global and local models from one variant, plus codec flow, waveform decoder, RVQ and tokenizer. Encoder files are optional. Global and local precision can differ, but their model variant must match.',
              ),
            )}
          </div>
        )}
        {activeSection === 'flash' &&
          renderSimpleGroup(
            roleFiles('flash'),
            t(
              'models.flash.info',
              'ACE Music v1 Flash needs all three files: the looped language model, the DiT and the decoder. Weights are under the ACE Music v1 Flash Community License.',
            ),
          )}
        {activeSection === 'stablestep' && (
          <StableStepTab files={roleFiles('stablestep')} {...rowProps} />
        )}
        {activeSection === 'supersep' &&
          renderSimpleGroup(roleFiles('supersep'), ROLE_INFO.supersep)}
        {activeSection === 'whisper' && renderSimpleGroup(roleFiles('whisper'), ROLE_INFO.whisper)}
        {activeSection === 'mm3' && (
          <div className="space-y-3">
            {renderSimpleGroup(mm3Files, ROLE_INFO.mm3)}
            <Mm3TrtGroup
              onnxFile={mm3TrtOnnx}
              coreFiles={mm3TrtCore}
              builderFiles={mm3TrtBuilders}
              {...rowProps}
            />
          </div>
        )}
        {activeSection === 'moss' && renderSimpleGroup(roleFiles('moss'), ROLE_INFO.moss)}
        {activeSection === 'muscriptor' &&
          renderSimpleGroup(
            roleFiles('muscriptor'),
            t(
              'models.muscriptor.info',
              'MuScriptor turns audio into multi-instrument MIDI in MIDI Studio, and Beat This! gives it tempo and bar lines. Each model is its weights plus a config.json, and both must be present. The MuScriptor weights are gated on Hugging Face (CC BY-NC 4.0): open the model page, request access, then save a read token in MIDI Studio or on the StableStep tab before you download. Beat This! is not gated. The weights are not mirrored here, and a download you made before this release keeps working where it is.',
            ),
          )}
        {activeSection === 'yue2' && <Yue2Tab files={roleFiles('yue2')} {...rowProps} />}
      </div>
    </div>
  );
};
