// SourceSelector.tsx — Upload or pick an existing track for stem extraction.
//
// The shell owns the upload zone, the current selection and the picker's
// open state; the library list itself lives in sourceSelector/SongPicker.
import React, { useCallback, useRef, useState } from 'react';
import { Music, Upload, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useUpload } from '@/queries/writes';
import { SongPicker, type SourceMeta } from './sourceSelector/SongPicker';
import { styles } from './sourceSelector/styles';

interface SourceSelectorProps {
  sourceAudioUrl: string;
  sourceFileName: string;
  onSourceChange: (url: string, fileName: string, meta?: SourceMeta) => void;
}

export const SourceSelector: React.FC<SourceSelectorProps> = ({
  sourceAudioUrl,
  sourceFileName,
  onSourceChange,
}) => {
  const { t } = useTranslation();
  const [uploadDragging, setUploadDragging] = useState(false);
  const { mutate: uploadAudio, isPending: uploading } = useUpload<{ audio_url?: string }>();
  const [showPicker, setShowPicker] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const handleUpload = useCallback(
    (file: File) => {
      uploadAudio({
        path: '/upload/audio',
        files: [{ field: 'audio', file }],
        onSuccess: (data) => {
          if (data.audio_url) onSourceChange(data.audio_url, file.name);
        },
      });
    },
    [onSourceChange, uploadAudio],
  );

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setUploadDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) handleUpload(file);
  };

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleUpload(file);
  };

  return (
    <div style={styles.container}>
      <h3 style={styles.sectionTitle}>{t('stem.sourceAudio')}</h3>

      {/* Current selection */}
      {sourceAudioUrl && (
        <div style={styles.selectedSource}>
          <Music size={14} style={{ color: '#a78bfa', flexShrink: 0 }} />
          <span style={styles.selectedName}>{sourceFileName}</span>
          <button onClick={() => onSourceChange('', '')} style={styles.clearButton}>
            <X size={12} />
          </button>
        </div>
      )}

      {/* Upload zone */}
      <div
        style={{
          ...styles.uploadZone,
          borderColor: uploadDragging ? '#a78bfa' : 'rgba(255,255,255,0.1)',
          background: uploadDragging ? 'rgba(167,139,250,0.08)' : 'rgba(255,255,255,0.03)',
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setUploadDragging(true);
        }}
        onDragLeave={() => setUploadDragging(false)}
        onDrop={handleDrop}
        onClick={() => fileRef.current?.click()}
      >
        <input
          ref={fileRef}
          type="file"
          accept="audio/*"
          style={{ display: 'none' }}
          onChange={handleFileInput}
        />
        {uploading ? (
          <span style={styles.uploadText}>Uploading...</span>
        ) : (
          <>
            <Upload size={20} style={{ color: '#888' }} />
            <span style={styles.uploadText}>{t('stem.dropAudioOrUpload')}</span>
            <span style={styles.uploadHint}>MP3, WAV, FLAC, AIFF, OGG</span>
          </>
        )}
      </div>

      {/* Divider */}
      <div style={styles.divider}>
        <span style={styles.dividerText}>{t('stem.orPickFromLibrary')}</span>
      </div>

      {/* Song picker toggle */}
      <button onClick={() => setShowPicker(!showPicker)} style={styles.pickerToggle}>
        <Music size={14} />
        {showPicker ? t('stem.hideLibrary') : t('stem.browseLibrary')}
      </button>

      {showPicker && (
        <SongPicker
          sourceAudioUrl={sourceAudioUrl}
          onPick={onSourceChange}
          onClose={() => setShowPicker(false)}
        />
      )}
    </div>
  );
};

