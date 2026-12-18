// PromptDialog.tsx — the shared text prompt.
//
// `window.prompt` was the last native dialog in the app: two "Set Custom
// Image" menu items each called it directly, so the question was unstyled,
// blocking and impossible to translate. This renders the same one-line
// question through the Modal shell with the app's controls, and keeps
// `window.prompt`'s answer contract — a string, or null when cancelled.

import React, { useId, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Modal } from './Modal';

export interface PromptDialogProps {
  title: string;
  message?: string;
  label?: string;
  placeholder?: string;
  defaultValue?: string;
  confirmLabel?: string;
  /** An empty answer is meaningful (clearing a value); by default it is refused. */
  allowEmpty?: boolean;
  onConfirm: (value: string) => void;
  onCancel: () => void;
}

export const PromptDialog: React.FC<PromptDialogProps> = ({
  title,
  message,
  label,
  placeholder,
  defaultValue = '',
  confirmLabel,
  allowEmpty = false,
  onConfirm,
  onCancel,
}) => {
  const { t } = useTranslation();
  const titleId = useId();
  const fieldId = useId();
  const [value, setValue] = useState(defaultValue);
  const submit = allowEmpty || value.trim().length > 0;

  return (
    <Modal
      onClose={onCancel}
      labelledBy={titleId}
      panelClassName="w-full max-w-md rounded-2xl p-6 space-y-4"
    >
      <h3 id={titleId} className="text-lg font-bold text-zinc-900 dark:text-white">
        {title}
      </h3>
      {message && <p className="text-sm text-zinc-700 dark:text-zinc-300">{message}</p>}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (submit) onConfirm(value);
        }}
        className="space-y-2"
      >
        {label && (
          <label
            htmlFor={fieldId}
            className="block text-xs font-medium text-zinc-600 dark:text-zinc-400"
          >
            {label}
          </label>
        )}
        <input
          id={fieldId}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          placeholder={placeholder}
          spellCheck={false}
          className="w-full rounded-lg border border-zinc-200 bg-zinc-100 px-3 py-2 text-sm text-zinc-800 outline-none focus:border-cyan-500 dark:border-white/10 dark:bg-zinc-800 dark:text-zinc-200"
        />
        <div className="flex items-center justify-end gap-3 pt-2">
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg bg-zinc-100 px-4 py-2 font-semibold text-zinc-800 transition-colors hover:bg-zinc-300 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700"
          >
            {t('common.cancel')}
          </button>
          <button
            type="submit"
            disabled={!submit}
            className="rounded-lg bg-pink-600 px-4 py-2 font-semibold text-white transition-colors hover:bg-pink-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {confirmLabel || t('common.confirm')}
          </button>
        </div>
      </form>
    </Modal>
  );
};
