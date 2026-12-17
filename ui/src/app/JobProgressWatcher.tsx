import React, { useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import { useJobProgressWatcher } from '@/hooks/useJobProgress';

// Tab title "(N) 43% · HOT-Step" + done notification while the tab is hidden.
// Own component so the queue subscription re-renders only this, not AppContent.

export const JobProgressWatcher: React.FC = () => {
  const { t } = useTranslation();
  const doneBody = useCallback((name: string) => t('jobs.doneBody', { name }), [t]);
  useJobProgressWatcher(t('jobs.doneTitle'), doneBody);
  return null;
};
