import React from 'react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';

export type Yue2Renderer = 'yue2' | 'flash';

/** What turns a YuE2 song's music codes into audio: the reverse of Flash's Renderer: YuE2. A Create or
 *  Cover Studio field sent with each job (flashRendererParams), not a YuE2 setting other studios read. */
export const Yue2RendererSelect: React.FC<{ value: Yue2Renderer; onChange: (value: Yue2Renderer) => void }> = ({ value, onChange }) => {
  const { t } = useTranslation();
  const label = t('createPanel.yue2Renderer', 'Renderer');
  return <div className="space-y-2">
    <ParamLabel label={label}
      info={t('createPanel.yue2RendererInfo', 'What turns the music YuE2 composes into audio. YuE2 is its own renderer. Flash DiT renders the same music with ACE Music Flash: the same notes, structure and word timing, with Flash\'s sound. It uses the DiT and decoder picked in Flash mode, with that mode\'s solver, steps and guidance; Flash and NAR adapters are not used. Flash renders songs of up to 10 minutes, one take each. Build by section always renders with YuE2.')} />
    <StyledSelect accent="pink" aria-label={label} value={value} onChange={v => onChange(v as Yue2Renderer)}
      options={[{ value: 'yue2', label: 'YuE2' }, { value: 'flash', label: 'Flash DiT' }]} />
  </div>;
};
