// ShellGuided.tsx — layout option B: labelled grouped nav, Source / Shape /
// Render columns, advanced drawer, activity column.

import React, { useState } from 'react';
import {
  SlidersHorizontal,
  X,
  Settings as SettingsIcon,
} from 'lucide-react';
import { Button } from '../Button';
import { SectionPanel } from '../Panels';
import { Tabs } from '../Tabs';
import { NAV_GROUPS } from './data';
import { useMock } from './state';
import { Folds, GenerateButton } from './blocks';
import { type CreateMode, ModeTabs, CreateSource, CreateShape, Basics, CoverSource, CoverShape } from './pages';
import { Player, QueueList, RecentList, TopBar, PageBody } from './chrome';

export const GuidedLayout: React.FC = () => {
  const { page, go, generating } = useMock();
  const [mode, setMode] = useState<CreateMode>('custom');
  const [drawer, setDrawer] = useState(false);
  const [actTab, setActTab] = useState('queue');
  const renderCol = (label: string) => (
    <div className="space-y-3">
      <Basics />
      <Button
        variant="secondary"
        className="w-full"
        aria-expanded={drawer}
        onClick={() => setDrawer((d) => !d)}
      >
        <SlidersHorizontal size={16} /> Advanced
      </Button>
      <GenerateButton label={label} />
    </div>
  );
  const colHead = (n: number, t: string) => (
    <div className="kit-module-label !px-1 !pb-1.5">
      {n}. {t}
    </div>
  );
  const create = (
    <SectionPanel
      title="Create"
      led={{ state: generating ? 'generating' : 'ok', label: generating ? 'Generating' : 'Ready' }}
      actions={<ModeTabs mode={mode} set={setMode} />}
      className="h-full"
      bodyClassName="grid grid-cols-[1.3fr_1fr_0.9fr] gap-5 overflow-y-auto"
    >
      <div>
        {colHead(1, 'Source')}
        <CreateSource mode={mode} />
      </div>
      <div>
        {colHead(2, 'Shape')}
        <CreateShape />
      </div>
      <div>
        {colHead(3, 'Render')}
        {renderCol('Generate')}
      </div>
    </SectionPanel>
  );
  const cover = (
    <SectionPanel
      title="Cover Studio"
      led={{ state: generating ? 'generating' : 'ok', label: generating ? 'Generating' : 'Ready' }}
      className="h-full"
      bodyClassName="grid grid-cols-[1.3fr_1fr_0.9fr] gap-5 overflow-y-auto"
    >
      <div>
        {colHead(1, 'Source')}
        <CoverSource />
      </div>
      <div>
        {colHead(2, 'Shape')}
        <CoverShape />
      </div>
      <div>
        {colHead(3, 'Render')}
        {renderCol('Generate cover')}
      </div>
    </SectionPanel>
  );
  return (
    <div className="flex h-full flex-col bg-surface-chassis">
      <TopBar />
      <div className="flex min-h-0 flex-1 gap-3 p-3">
        <nav
          aria-label="Navigation"
          className="kit-section flex w-52 shrink-0 flex-col gap-3 overflow-y-auto p-2"
        >
          {NAV_GROUPS.map((g) => (
            <div key={g.label}>
              <div className="px-2.5 pb-1 text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
                {g.label}
              </div>
              {g.items.map((n) => (
                <button
                  key={n.id}
                  type="button"
                  aria-current={page === n.id || undefined}
                  onClick={() => go(n.id)}
                  className="kit-item kit-focus w-full"
                >
                  <n.icon
                    size={16}
                    className={page === n.id ? 'text-tint-ink' : 'text-ink-muted'}
                  />
                  <span className="text-sm">{n.label}</span>
                </button>
              ))}
            </div>
          ))}
          <button
            type="button"
            aria-current={page === 'settings' || undefined}
            onClick={() => go('settings')}
            className="kit-item kit-focus mt-auto w-full"
          >
            <SettingsIcon size={16} className="text-ink-muted" />
            <span className="text-sm">Settings</span>
          </button>
        </nav>
        <div className="min-w-0 flex-1">
          <PageBody create={create} cover={cover} />
        </div>
        {/* In the flow, not over it: the page squeezes so Generate stays in view. */}
        <div
          className={`shrink-0 overflow-hidden transition-[width,visibility] duration-200 ${drawer ? 'w-[420px]' : 'invisible w-0'}`}
        >
          <aside
            aria-label="Advanced"
            aria-hidden={!drawer}
            className="kit-section h-full w-[420px]"
          >
            <header className="kit-section-head">
              <h2 className="kit-section-title">Advanced</h2>
              <span className="text-xs text-ink-muted">Shared by every page</span>
              <Button
                iconOnly
                className="ml-auto"
                aria-label="Close advanced"
                variant="ghost"
                onClick={() => setDrawer(false)}
              >
                <X size={16} />
              </Button>
            </header>
            <div className="kit-section-body overflow-y-auto">
              <Folds />
            </div>
          </aside>
        </div>
        <SectionPanel
          title="Activity"
          className="w-[340px] shrink-0"
          bodyClassName="space-y-3 overflow-y-auto"
          footer={
            <div className="w-full">
              <Player />
            </div>
          }
        >
          <Tabs
            aria-label="Activity"
            value={actTab}
            onChange={setActTab}
            items={[
              { value: 'queue', label: 'Queue' },
              { value: 'recent', label: 'Recent' },
            ]}
          />
          {actTab === 'queue' ? <QueueList /> : <RecentList />}
        </SectionPanel>
      </div>
    </div>
  );
};
