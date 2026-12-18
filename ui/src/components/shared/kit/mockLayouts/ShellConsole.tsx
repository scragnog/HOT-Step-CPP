// ShellConsole.tsx — layout option A: icon rail, right inspector, bottom dock.

import React, { useState } from 'react';
import {
  ChevronDown,
} from 'lucide-react';
import { Button } from '../Button';
import { SectionPanel } from '../Panels';
import { Tabs } from '../Tabs';
import { ALL_NAV } from './data';
import { useMock } from './state';
import { Folds, GenerateButton } from './blocks';
import { type CreateMode, ModeTabs, CreateSource, CreateShape, CoverSource, CoverShape } from './pages';
import { Player, QueueList, RecentList, TopBar, PageBody } from './chrome';

export const ConsoleLayout: React.FC = () => {
  const { page, go, generating } = useMock();
  const [mode, setMode] = useState<CreateMode>('custom');
  const [dock, setDock] = useState(true);
  const [dockTab, setDockTab] = useState('queue');
  const inspector = (
    <SectionPanel
      title="Inspector"
      actions={<span className="text-xs text-ink-muted">Shared by every page</span>}
      className="w-[400px] shrink-0"
      bodyClassName="overflow-y-auto"
      footer={
        <div className="w-full">
          <GenerateButton label={page === 'cover' ? 'Generate cover' : 'Generate'} />
        </div>
      }
    >
      <Folds />
    </SectionPanel>
  );
  const create = (
    <>
      <SectionPanel
        title="Create"
        led={{
          state: generating ? 'generating' : 'ok',
          label: generating ? 'Generating' : 'Ready',
        }}
        actions={<ModeTabs mode={mode} set={setMode} />}
        className="min-w-0 flex-1"
        bodyClassName="grid grid-cols-2 gap-4 overflow-y-auto"
      >
        <CreateSource mode={mode} />
        <CreateShape />
      </SectionPanel>
      {inspector}
    </>
  );
  const cover = (
    <>
      <SectionPanel
        title="Cover Studio"
        led={{
          state: generating ? 'generating' : 'ok',
          label: generating ? 'Generating' : 'Ready',
        }}
        className="min-w-0 flex-1"
        bodyClassName="grid grid-cols-2 gap-4 overflow-y-auto"
      >
        <CoverSource />
        <CoverShape />
      </SectionPanel>
      {inspector}
    </>
  );
  const wide = page === 'create' || page === 'cover';
  return (
    <div className="flex h-full flex-col bg-surface-chassis">
      <TopBar />
      <div className="flex min-h-0 flex-1 gap-3 p-3">
        <nav
          aria-label="Navigation"
          className="kit-section flex w-14 shrink-0 flex-col items-center gap-1 p-1.5"
        >
          {ALL_NAV.map((n) => (
            <button
              key={n.id}
              type="button"
              data-tooltip={n.label}
              aria-label={n.label}
              aria-current={page === n.id || undefined}
              onClick={() => go(n.id)}
              className="kit-item kit-focus !justify-center !p-2.5"
            >
              <n.icon size={18} className={page === n.id ? 'text-tint-ink' : 'text-ink-muted'} />
            </button>
          ))}
        </nav>
        {wide ? (
          <PageBody create={create} cover={cover} />
        ) : (
          <div className="min-w-0 flex-1">
            <PageBody create={create} cover={cover} />
          </div>
        )}
      </div>
      <section aria-label="Dock" className="kit-section mx-3 mb-3 shrink-0 !rounded-panel">
        <div className="flex items-center gap-4 px-4 py-2.5">
          <div className="flex-1">
            <Player />
          </div>
          <Button
            iconOnly
            aria-label={dock ? 'Collapse dock' : 'Expand dock'}
            aria-expanded={dock}
            variant="ghost"
            onClick={() => setDock((d) => !d)}
          >
            <ChevronDown size={16} className={dock ? '' : 'rotate-180'} />
          </Button>
        </div>
        {dock && (
          <div className="h-52 space-y-3 overflow-y-auto border-t border-black/30 p-3">
            <Tabs
              aria-label="Dock"
              value={dockTab}
              onChange={setDockTab}
              items={[
                { value: 'queue', label: 'Queue' },
                { value: 'recent', label: 'Recent' },
              ]}
            />
            {dockTab === 'queue' ? <QueueList /> : <RecentList />}
          </div>
        )}
      </section>
    </div>
  );
};
