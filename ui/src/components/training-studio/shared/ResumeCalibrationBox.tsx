// ResumeCalibrationBox.tsx — the three post-run switches both trainers share:
// resume from the newest run, calibrate afterwards, and let that calibration
// repoint this artist's album presets.
//
// Split out of `TrainDitForm` and `TrainLmForm`, which carried byte-identical
// blocks apart from their i18n prefix. The third toggle only exists while
// calibration is on — repointing presets it never scored is a contradiction —
// so the two cannot be separated into independent rows.

import React from 'react';
import { useTranslation } from 'react-i18next';

import { Toggle } from '@/components/shared/controls/Toggle';

export type ResumeCalibrationBoxProps = {
  resumeFromLatest: boolean;
  calibrate: boolean;
  calibrateRepoint: boolean;
  /** The form's server defaults; the reset icons compare against them. */
  defaults: { resumeFromLatest: boolean; calibrate: boolean; calibrateRepoint: boolean };
  disabled: boolean;
  onChange: (patch: {
    resumeFromLatest?: boolean;
    calibrate?: boolean;
    calibrateRepoint?: boolean;
  }) => void;
  /** i18n prefix: the DiT form's labels live under `...train.dit.*`, the LM's
   *  under `...train.*`. */
  keyPrefix: string;
};

export const ResumeCalibrationBox: React.FC<ResumeCalibrationBoxProps> = ({
  resumeFromLatest,
  calibrate,
  calibrateRepoint,
  defaults,
  disabled,
  onChange,
  keyPrefix,
}) => {
  const { t } = useTranslation();

  return (
    <div className="flex flex-col gap-2 rounded-lg border border-zinc-200 dark:border-white/5 px-3 py-2.5">
      <Toggle
        accent="amber"
        checked={resumeFromLatest}
        disabled={disabled}
        onChange={(v) => onChange({ resumeFromLatest: v })}
        label={t(`${keyPrefix}resumeFromLatest`)}
        info={t(`${keyPrefix}resumeFromLatestInfo`)}
        meta="Default on"
        defaultValue={defaults.resumeFromLatest}
      />
      <Toggle
        accent="amber"
        checked={calibrate}
        disabled={disabled}
        onChange={(v) => onChange({ calibrate: v })}
        label={t(`${keyPrefix}calibrate`)}
        info={t(`${keyPrefix}calibrateInfo`)}
        meta="Default off"
        defaultValue={defaults.calibrate}
      />
      {calibrate && (
        <div className="pl-6">
          <Toggle
            accent="amber"
            checked={calibrateRepoint}
            disabled={disabled}
            onChange={(v) => onChange({ calibrateRepoint: v })}
            label={t(`${keyPrefix}calibrateRepoint`)}
            info={t(`${keyPrefix}calibrateRepointInfo`)}
            meta="Default on"
            defaultValue={defaults.calibrateRepoint}
          />
        </div>
      )}
    </div>
  );
};
