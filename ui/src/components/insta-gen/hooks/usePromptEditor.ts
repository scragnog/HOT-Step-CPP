// usePromptEditor.ts — the Lyrics + AI system prompt: what the user has typed,
// whether it is custom, and saving or resetting it.
//
// Split out of `InstaGenPanel.tsx`, which had seven pieces of prompt state and
// two async handlers inline between its subject field and its generate button.
//
// The prompt itself is a query, not a cache read: it is fetched the first time
// the editor is opened (most sessions never touch it) and observed from there,
// so a save or reset on another screen is reflected here without a manual read.

import { useCallback, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';

import { inspirePromptOptions } from '@/queries/studios/resources';
import { resetInstagenPrompt, saveInstagenPrompt } from '@/services/inspireApi';
import { queryManager } from '@/queries/invalidation';
import { confirmAction } from '@/stores/confirmStore';
import { confirmDiscardChanges } from '@/utils/confirmations';

export function usePromptEditor() {
  const client = useQueryClient();
  const [open, setOpen] = useState(false);
  const [edited, setEdited] = useState<string | null>(null);
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);

  const promptQuery = useQuery({ ...inspirePromptOptions(), enabled: open });
  const serverContent = promptQuery.data
    ? promptQuery.data.custom || promptQuery.data.default_content
    : '';
  // `edited` is null until the user types: until then the server copy is what
  // the textarea shows, so a refetch after a save lands without a reset.
  const content = edited ?? serverContent;

  const toggle = useCallback(() => {
    setOpen((value) => !value);
  }, []);

  const setContent = useCallback((value: string) => {
    setEdited(value);
    setDirty(true);
  }, []);

  const save = useCallback(async () => {
    setSaving(true);
    try {
      await saveInstagenPrompt(content);
      await queryManager.invalidate(client, inspirePromptOptions().queryKey);
      setEdited(null);
      setDirty(false);
    } catch {
      /* the save button stays dirty; nothing to report */
    }
    setSaving(false);
  }, [client, content]);

  const reset = useCallback(async () => {
    const ok = await confirmAction(
      confirmDiscardChanges({
        what: 'your customizations',
        title: 'Reset to the default prompt?',
      }),
    );
    if (!ok) return;
    try {
      await resetInstagenPrompt();
      await queryManager.invalidate(client, inspirePromptOptions().queryKey);
      setEdited(null);
      setDirty(false);
    } catch {
      /* ignore */
    }
  }, [client]);

  return {
    open,
    content,
    dirty,
    isCustom: !!promptQuery.data?.custom,
    saving,
    toggle,
    setContent,
    save,
    reset,
  };
}

export type PromptEditor = ReturnType<typeof usePromptEditor>;
