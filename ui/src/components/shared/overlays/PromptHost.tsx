// PromptHost.tsx — renders whatever askText() was asked to ask.
//
// Mounted once at the app root beside ConfirmHost. The key is the request id,
// so a second prompt starts from its own default instead of reusing the text
// typed into the first one.

import React from 'react';
import { PromptDialog } from './PromptDialog';
import { useConfirmStore } from '@/stores/confirmStore';

export const PromptHost: React.FC = () => {
  const pending = useConfirmStore((s) => s.pending);
  const answer = useConfirmStore((s) => s.answer);

  if (!pending || pending.kind !== 'prompt') return null;
  return (
    <PromptDialog
      key={pending.id}
      title={pending.title}
      message={pending.message}
      label={pending.label}
      placeholder={pending.placeholder}
      defaultValue={pending.defaultValue}
      confirmLabel={pending.confirmLabel}
      allowEmpty={pending.allowEmpty}
      onConfirm={(value) => answer(value)}
      onCancel={() => answer(null)}
    />
  );
};
