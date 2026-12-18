import React, { useId } from 'react';
import { useTranslation } from 'react-i18next';
import { HOTKEY_HELP } from '@/utils/hotkeys';
import { Modal } from '@/components/shared/overlays/Modal';
import { useGlobalEvent } from '@/hooks/useGlobalEvent';

/** Small cheat sheet for the global keyboard shortcuts ("?"). */
export const HotkeyHelpModal: React.FC<{ onClose: () => void }> = ({ onClose }) => {
  const { t } = useTranslation();
  const titleId = useId();
  // The same key that opened the sheet closes it. A registered global listener,
  // not a hand-written pair, so the handler is never re-bound per paint.
  useGlobalEvent('keydown', (e) => {
    if (e.key === '?') {
      e.preventDefault();
      onClose();
    }
  });
  return (
    <Modal onClose={onClose} labelledBy={titleId} panelClassName="w-80 max-w-[90vw] p-4">
      <>
        <h2 id={titleId} className="text-sm font-semibold mb-3">
          {t('hotkeys.title')}
        </h2>
        <table className="w-full text-xs">
          <tbody>
            {HOTKEY_HELP.map((row) => (
              <tr key={row.keys} className="border-t border-zinc-100 dark:border-zinc-800">
                <td className="py-1.5 pr-3 whitespace-nowrap">
                  <kbd className="px-1.5 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 font-mono">
                    {row.keys}
                  </kbd>
                </td>
                <td className="py-1.5 text-zinc-600 dark:text-zinc-300">
                  {t(`hotkeys.actions.${row.action}`)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-3 text-[11px] text-zinc-500">{t('hotkeys.note')}</p>
      </>
    </Modal>
  );
};
