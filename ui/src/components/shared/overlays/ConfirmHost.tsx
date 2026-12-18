// ConfirmHost.tsx — renders whatever confirmAction() was asked to confirm.
//
// Mounted once at the app root. Portalled to body so a dialog opened from
// inside a transformed or scrolling container is still centred on the viewport.

import React from 'react';
import { createPortal } from 'react-dom';
import { ConfirmDialog } from './ConfirmDialog';
import { useConfirmStore } from '@/stores/confirmStore';

export const ConfirmHost: React.FC = () => {
  const pending = useConfirmStore((s) => s.pending);
  const settle = useConfirmStore((s) => s.settle);

  // The store also carries prompt requests; PromptHost renders those.
  if (!pending || pending.kind !== 'confirm') return null;
  return createPortal(
    <ConfirmDialog
      isOpen
      title={pending.title}
      message={pending.message}
      confirmLabel={pending.confirmLabel}
      danger={pending.danger}
      onConfirm={() => settle(true)}
      onCancel={() => settle(false)}
    />,
    document.body,
  );
};
