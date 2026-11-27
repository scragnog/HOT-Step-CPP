import { useEffect } from 'react';
import { usePlugins, useVstChain, vocalLanguages, type SkinPlugin } from '../../../../skin-api';
import { defineService } from '../../app/register/services.ts';
import type { ListsService } from '../../app/services/lists.ts';
import { useDesk } from '../../app/store/desk.ts';

const languages = [...vocalLanguages()];
const options = (plugins: readonly SkinPlugin[] = []) =>
  plugins.map(({ name, display }) => ({ value: name, label: display || name }));

let lists: Awaited<ReturnType<ListsService['lists']>> = { languages };
let chain: Awaited<ReturnType<ListsService['vstChain']>> = { plugins: [] };

export function registerLists(): void {
  defineService('lists', {
    lists: async () => lists,
    vstChain: async () => chain,
  });
}

export function useListsBridge(): void {
  const plugins = usePlugins();
  const vst = useVstChain();
  useEffect(() => {
    lists = {
      languages,
      'plugins.solver': options(plugins?.solvers),
      'plugins.scheduler': options(plugins?.schedulers),
      'plugins.guidance': options(plugins?.guidance),
      'plugins.postprocess': options(plugins?.postprocess),
    };
    chain = { plugins: vst.map(({ name, enabled }) => ({ name, enabled })) };
    useDesk.getState().told({ lists, vstPlugins: chain.plugins.length });
  }, [plugins, vst]);
}
