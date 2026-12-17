// Mm3LaunderToggle.tsx — which codes cache the MM3 run trains on.
//
// Split out of `Mm3TrainCard.tsx`. Only rendered when a cover-laundered cache
// exists: a dataset without one trains on the standard cache with no extra UI at
// all, which is why this is a conditional single control rather than a section.

import React from 'react';
import { useTranslation } from 'react-i18next';

import { Toggle } from '@/components/shared/controls/Toggle';

export type Mm3LaunderToggleProps = {
  /** Tracks in the laundered cache; > 0 is what makes this render. */
  laundered: number;
  checked: boolean;
  onChange: (checked: boolean) => void;
};

export const Mm3LaunderToggle: React.FC<Mm3LaunderToggleProps> = ({
  laundered,
  checked,
  onChange,
}) => {
  const { t } = useTranslation();

  return (
    <div className="mb-3">
      <Toggle
        accent="amber"
        checked={checked}
        onChange={onChange}
        disabled={!laundered}
        label={t('trainingStudio.mm3.trainLaunderLabel', 'Train on cover-laundered codes')}
        info={t(
          'trainingStudio.mm3.trainLaunderBlurb',
          'Trains on the vocal-forward code targets for dense mixes ({{n}} tracks laundered) ' +
            'instead of the standard cache. Off: the standard cache, exactly as before.',
          { n: laundered },
        )}
      />
    </div>
  );
};
