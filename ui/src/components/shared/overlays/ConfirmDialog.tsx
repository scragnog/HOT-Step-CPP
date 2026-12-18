// ConfirmDialog.tsx — Modal confirmation dialog
// Ported from hot-step-9000.

import React, { useId } from 'react';
import { useTranslation } from 'react-i18next';
import { Modal } from '@/components/shared/overlays/Modal';

interface ConfirmDialogProps {
  isOpen: boolean;
  title: string;
  message: string;
  confirmLabel?: string;
  danger?: boolean;
  /** Extra controls between the message and the buttons (e.g. "Don't ask
   *  again"). One dialog shape for every confirmation, including the phone
   *  playlist delete that used to hand-roll its own. */
  children?: React.ReactNode;
  onConfirm: () => void;
  onCancel: () => void;
}

export const ConfirmDialog: React.FC<ConfirmDialogProps> = ({
  isOpen,
  title,
  message,
  confirmLabel,
  danger = false,
  children,
  onConfirm,
  onCancel,
}) => {
  const { t } = useTranslation();
  const titleId = useId();
  if (!isOpen) return null;

  // Focus moves in on open, Tab stays inside, Escape cancels and closing hands
  // focus back to the opener — all owned by the Modal shell.
  return (
    <Modal onClose={onCancel} labelledBy={titleId} panelClassName="p-6 max-w-md w-full">
      <>
        <h3 id={titleId} className="text-lg font-bold text-zinc-900 dark:text-white mb-2">
          {title}
        </h3>
        {/* pre-line: a prompt that lists what will go keeps its line breaks. */}
        <p className="text-sm text-zinc-700 dark:text-zinc-300 mb-4 whitespace-pre-line">
          {message}
        </p>
        {children && <div className="mb-6">{children}</div>}
        <div className={`flex items-center justify-end gap-3 ${children ? '' : 'mt-2'}`}>
          <button
            onClick={onCancel}
            className="px-4 py-2 rounded-lg bg-zinc-100 dark:bg-zinc-800 text-zinc-800 dark:text-zinc-200 font-semibold hover:bg-zinc-300 dark:hover:bg-zinc-700 transition-colors"
          >
            {t('common.cancel')}
          </button>
          <button
            onClick={onConfirm}
            className={`px-4 py-2 rounded-lg font-semibold transition-colors ${
              danger
                ? 'bg-red-600 text-white hover:bg-red-500'
                : 'bg-pink-600 text-white hover:bg-pink-500'
            }`}
          >
            {confirmLabel || t('common.confirm')}
          </button>
        </div>
      </>
    </Modal>
  );
};
