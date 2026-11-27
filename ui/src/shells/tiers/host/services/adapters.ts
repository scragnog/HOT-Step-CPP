import { useEffect } from 'react';
import { useAdapterFiles, useBackendModels, useParam, type SkinAdapterFile } from '../../../../skin-api';
import { defineService } from '../../app/register/services.ts';
import type { AdapterFile } from '../../app/services/adapters.ts';
import { useDesk } from '../../app/store/desk.ts';
import { adapterLists } from '../../derive.ts';

const adapterFile = ({ path, kind }: SkinAdapterFile): AdapterFile =>
  ({ file: path, type: kind === 'lokr' ? 'LoKr' : 'LoRA' });

let slots: AdapterFile[][] = [[], [], []];
let planner: AdapterFile[] = [];

export function registerAdapters(): void {
  defineService('adapters', {
    slots: async engine => engine === 'ace' ? slots : [],
    planner: async () => planner,
  });
}

export function useAdaptersBridge(): void {
  const ditFolder = useParam<string>('adapterFolder').value;
  const lmFolder = useParam<string>('lmAdapterFolder').value;
  const { files: dit } = useAdapterFiles('dit', ditFolder);
  const { files: lm } = useAdapterFiles('lm', lmFolder);
  const defaultDit = useBackendModels('ace')?.adapters;

  useEffect(() => {
    // With no custom folder, the ACE catalogue lists files in the engine's adapter directory.
    const files: AdapterFile[] = ditFolder ? dit.map(adapterFile)
      : (defaultDit ?? []).map(file => ({ file, type: 'LoRA' }));
    slots = [files, files, files];
    planner = lm.map(adapterFile);
    useDesk.getState().told({ lists: adapterLists('ace', slots, planner) });
  }, [ditFolder, dit, lm, defaultDit]);
}
