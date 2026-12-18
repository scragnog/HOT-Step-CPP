import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { useTrainingStore } from '@/stores/trainingStore';

export function Yue2PreviewTrackPicker({
  datasetId,
  value,
  defaultLabel,
  disabled,
  onChange,
  className,
}: {
  datasetId: string;
  value: string;
  defaultLabel: string;
  disabled?: boolean;
  onChange: (sampleId: string) => void;
  className?: string;
}) {
  const { t } = useTranslation();
  const detailId = useTrainingStore((s) => s.detail?.id);
  const samples = useTrainingStore((s) => s.samplesById);
  const order = useTrainingStore((s) => s.sampleOrder);
  const options = [{ value: '', label: defaultLabel }];
  if (datasetId === detailId) {
    for (const id of order) {
      const track = samples[id];
      if (
        track &&
        !track.excluded &&
        !track.fileMissing &&
        /\.(wav|flac|mp3|ogg|m4a)$/i.test(track.filename)
      ) {
        options.push({ value: id, label: track.relPath });
      }
    }
  }
  if (value && !options.some((option) => option.value === value)) {
    options.push({
      value,
      label: t('trainingStudio.yue2.method.previewTrackUnavailable', 'Selected track unavailable'),
    });
  }
  const label = t('trainingStudio.yue2.method.previewTrack', 'Preview track');
  return (
    <div className={`flex min-w-0 flex-col gap-1 ${className ?? ''}`}>
      <ParamLabel
        label={label}
        info={t(
          'trainingStudio.yue2.method.previewTrackInfo',
          'Use a dataset track’s prepared style and lyrics as the preview prompt.',
        )}
      />
      <StyledSelect
        accent="amber"
        aria-label={label}
        className="w-full"
        value={value}
        options={options}
        disabled={disabled || options.length === 1}
        onChange={onChange}
      />
    </div>
  );
}
