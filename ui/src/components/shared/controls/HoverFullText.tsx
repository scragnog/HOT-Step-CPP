// HoverFullText.tsx — truncated text whose full content appears in a hover
// tooltip with a copy-to-clipboard button. Truncation style is controlled by
// the caller's `className` (e.g. "truncate" for one line, "line-clamp-2" for
// two). Used by the library table Style cell and the Song Details panel.

import React, { useRef, useState, useEffect } from 'react';
import { Copy, Check } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { HintButton } from '@/components/shared/controls/HintButton';
import { AnchoredPopover } from '@/components/shared/overlays/AnchoredPopover';
import { copyText } from '@/utils/storage/clipboard';
import { useCopiedFlag } from '@/hooks/useCopyFeedback';

interface HoverFullTextProps {
  text: string;
  /** Classes for the trigger element — controls truncation/appearance. */
  className?: string;
  /** Trigger tag. Default 'span'. */
  as?: 'span' | 'p' | 'div';
}

export const HoverFullText: React.FC<HoverFullTextProps> = ({
  text,
  className = '',
  as = 'span',
}) => {
  const [open, setOpen] = useState(false);
  const [copied, markCopied, clearCopied] = useCopiedFlag();
  const { t } = useTranslation();
  const ref = useRef<HTMLElement>(null);
  const hideTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const hasText = !!text && text.trim() !== '' && text !== '—';

  const cancelHide = () => {
    if (hideTimer.current) {
      clearTimeout(hideTimer.current);
      hideTimer.current = null;
    }
  };
  const hide = () => {
    setOpen(false);
    clearCopied();
  };
  const scheduleHide = () => {
    cancelHide();
    hideTimer.current = setTimeout(hide, 140);
  };
  const show = () => {
    cancelHide();
    setOpen(true);
  };
  useEffect(() => () => cancelHide(), []);

  const copy = (e: React.MouseEvent) => {
    e.stopPropagation();
    void copyText(text).then((ok) => {
      if (!ok) return;
      markCopied();
      cancelHide();
      hideTimer.current = setTimeout(hide, 1200);
    });
  };

  const Tag: React.ElementType = as;

  return (
    <>
      <Tag
        // ElementType erases the host element's own props, so name the one it
        // renders by default; the ref only ever measures the wrapper.
        ref={ref as React.Ref<HTMLDivElement>}
        className={className}
        onMouseEnter={hasText ? show : undefined}
        onMouseLeave={hasText ? scheduleHide : undefined}
      >
        {text}
      </Tag>
      {open && hasText && (
        <AnchoredPopover
          anchorRef={ref}
          open
          onClose={hide}
          className="p-2.5 text-xs text-zinc-700 dark:text-zinc-200 min-w-[200px] max-w-[420px]"
        >
          <div
            onMouseEnter={cancelHide}
            onMouseLeave={scheduleHide}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start gap-2">
              <span className="whitespace-pre-wrap break-words leading-relaxed flex-1 max-h-60 overflow-y-auto">
                {text}
              </span>
              <HintButton
                label={t('common.copy', 'Copy')}
                info={t('common.copyInfo', 'Copies this text to the clipboard.')}
                ariaLabel={copied ? t('common.copied', 'Copied') : t('common.copy', 'Copy')}
                onClick={copy}
                rootClassName="flex-shrink-0"
                className="flex-shrink-0 p-1 rounded text-zinc-500 hover:text-zinc-800 dark:hover:text-white hover:bg-black/5 dark:hover:bg-white/10 transition-colors"
              >
                {copied ? <Check size={13} className="text-emerald-400" /> : <Copy size={13} />}
              </HintButton>
            </div>
          </div>
        </AnchoredPopover>
      )}
    </>
  );
};
