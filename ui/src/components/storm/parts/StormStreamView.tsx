import { StormTimelineStrip } from './StormTimelineStrip';
import { StormComposeColumn } from './StormComposeColumn';
import { StormSamplerColumn } from './StormSamplerColumn';
import { StormLiveSection } from './StormLiveSection';
import type { useStormPageState } from '../hooks/useStormPageState';

type State = ReturnType<typeof useStormPageState>;

export function StormStreamView({ sp }: { sp: State }) {
  return (
    <>
      <StormTimelineStrip sp={sp} />
      <div className="flex-1 flex flex-col overflow-y-auto xl:flex-row xl:overflow-hidden">
        <StormComposeColumn sp={sp} />
        <StormSamplerColumn sp={sp} />
        <StormLiveSection sp={sp} mode={sp.mode} />
      </div>
    </>
  );
}
