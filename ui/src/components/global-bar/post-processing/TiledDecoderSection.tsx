// TiledDecoderSection.tsx — the Lua postprocess plugin that replaces the VAE
// decoder. ACE-coupled: another backend has no such decoder to hook.
import React, { useEffect } from 'react';
import { Zap } from 'lucide-react';
import { useGlobalParamsSlice, paramReset } from '@/stores/globalParamsStore';
import { usePluginRegistry } from '@/hooks/usePluginRegistry';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Accordion } from '../AccordionSection';
import { PluginControls } from '../PluginControls';
import { TILED_DECODER_KEYS } from './keys';

export const TiledDecoderSection: React.FC<{ aceCoupledOk: boolean }> = ({ aceCoupledOk }) => {
  const gp = useGlobalParamsSlice(TILED_DECODER_KEYS);
  const { postprocessPlugin, setPostprocessPlugin } = gp;
  const { registry } = usePluginRegistry();
  const postprocessPlugins = React.useMemo(
    () => registry.postprocess ?? [],
    [registry.postprocess],
  );

  useEffect(() => {
    // Auto-select first plugin if none selected; prefer V2.1 for ideal defaults
    if (postprocessPlugins.length && !postprocessPlugin) {
      const preferred =
        postprocessPlugins.find((p) => p.name === 'md_audio_tiled V2.1') || postprocessPlugins[0];
      setPostprocessPlugin(preferred.name);
    }
  }, [postprocessPlugins, postprocessPlugin, setPostprocessPlugin]);

  const selectedPostprocessPlugin =
    postprocessPlugins.find((p) => p.name === postprocessPlugin) || postprocessPlugins[0] || null;
  if (postprocessPlugins.length === 0) return null;
  return (
    <>
      {/* 0. Postprocess Plugin (Tiled Decoder) — runs before PP-VAE in pipeline.
          These are Lua plugins that hook ACE's VAE DECODE (md_audio_tiled.lua =
          "Tiled VAE decode"), so they have nothing to hook on a backend that
          does not use that VAE. */}
      {postprocessPlugins.length > 0 && aceCoupledOk && (
        <Accordion
          icon={<Zap size={14} />}
          label="Tiled Decoder"
          info="Replaces the built-in VAE decoder with a tiled decode pipeline: OLA crossfading, optional dual-pass merge, latent channel suppression, and a DSP chain (hum notch, stereo width, soft clip)."
          accentColor="cyan"
          persistKey="hs-ppAccordion-tiled"
          toggle={{ checked: gp.postprocessEnabled, onChange: gp.setPostprocessEnabled }}
          onReset={paramReset('postprocessEnabled')}
        >
          <div className="space-y-2 mt-2">
            {gp.postprocessEnabled && (
              <div className="space-y-2 pt-1">
                {postprocessPlugins.length > 1 && (
                  <StyledSelect
                    accent="cyan"
                    value={gp.postprocessPlugin}
                    onChange={gp.setPostprocessPlugin}
                    options={postprocessPlugins.map((p) => ({
                      value: p.name as string,
                      label: p.display || p.name,
                    }))}
                    className="w-full"
                  />
                )}
                {selectedPostprocessPlugin && (
                  <ParamLabel
                    label={`✓ ${selectedPostprocessPlugin.display || selectedPostprocessPlugin.name}`}
                    info={selectedPostprocessPlugin.description}
                    className="text-[10px] text-cyan-400/60 leading-relaxed"
                  />
                )}
                {selectedPostprocessPlugin?.params?.length > 0 && (
                  <PluginControls
                    pluginName={selectedPostprocessPlugin.name}
                    displayName={
                      selectedPostprocessPlugin.display || selectedPostprocessPlugin.name
                    }
                    accent={selectedPostprocessPlugin.accent || 'cyan'}
                    params={selectedPostprocessPlugin.params}
                    values={gp.pluginParams}
                    onChange={gp.setPluginParam}
                    onReset={() => gp.resetPluginParams(selectedPostprocessPlugin.name)}
                  />
                )}
              </div>
            )}
          </div>
        </Accordion>
      )}
    </>
  );
};
